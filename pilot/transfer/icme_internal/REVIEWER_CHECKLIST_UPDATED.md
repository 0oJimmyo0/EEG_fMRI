# ICME-R2B-R4 — Reviewer Checklist Updated (Public-Safe Evidence Only)

Status: update to frozen ICME-R0 `REVIEWER_CHECKLIST.md` (preserved unchanged). No manuscript prose, no literature review, no research-direction selection. All numbers traceable to `pilot/transfer/icme_internal/` artifacts; prior ICME-R2A external technical blockers preserved unchanged.

## Summary of new verified evidence (E1–E7)

- **E1 consolidated evidence:** 1593 rows (`CONSOLIDATED_RESULTS.csv`; 1117 checks / 0 failures); P2/P3/P4-B0/P5/P6-B1/P6-C/P6-D contracts kept separate; explicit missing/incompatible cells in `MISSING_CELLS.md` and CSV `record_type=missing_cell`.
- **E2 error decomposition:** 375 rows (`ERROR_DECOMPOSITION.csv`; 853 checks / 0 failures); per scan/ROI closure max abs `5.329e-15`; signed components bias²/scale/correlation; descriptive only (not causal mediation).
- **E3 robustness:** 480 rows (`PARTICIPANT_ROBUSTNESS.csv`; 856 checks / 0 failures); participant-cluster bootstrap seed 20261222/10,000 resamples descriptive; P6-B1 10-primary exact sign-flip/Holm and P5 exact sign-flip reproduced; 79 effect rows have LOO sign reversals (reported, no exclusions).
- **E4 matched-temporal-block experiment:** frozen manifest `17184cc752ca…`; qualification 178/0 PASS; complete matrix 576 outer fit states / 1152 arm configurations / 4320 held-scan predictions; independent replay 16739 checks / 0 failures (`E4_INDEPENDENT_REPLAY_PASS`); all conditions exactly 720 observations; B histories disjoint; report in `TEMPORAL_BLOCK_RESULTS.csv`.
- **E5 readout/dimensionality robustness:** 977 rows (`READOUT_ROBUSTNESS.csv`; 75 checks / 0 failures); P3/P6 matched-complexity, PCA64/128, pooling, montage bridge, effective rank, achieved df, alpha-boundary and random-control separation consolidated; E4 Arm A vs C direction disagreements explicitly counted.
- **E6 allocation efficiency:** 556 rows (`ALLOCATION_EFFICIENCY.csv`; 467 checks / 0 failures); complete observed grids (P6-B1 432, P6-C 96, P6-D 28); observed marginals N3→N6/N6→N9 and B360→B720/B720→B1440 with participant-level uncertainty on P6-B1; no extrapolation/financial claims.
- **E7 artifacts:** 6 vector PDF+SVG figures (`figures/`), LaTeX-ready tables (`tables/`), `CLAIM_EVIDENCE_MATRIX.md`, `RESOURCE_LEDGER.md`, independent verification receipt.

## Item-by-item reviewer checklist update

### 1. Novelty
Researcher-owned; unchanged. No novelty claim or literature review added here. The internal package isolates representation-dependent diversity effects, readout robustness, and temporal-block separation under fixed B720.

### 2. Independent dataset generalization
UNCHANGED BLOCKER: no external validation result. P4 NATVIEW excluded (0/22 eligible; P4-R infeasible); MULTI-CLARID ICME-R2A pilots remain technical-only exposed/blocked (pilot_A B720 support NO_GO; pilot_B/C TECHNICAL_BLOCKED due EEG reference/dummy-volume/preprocessing provenance, no fieldmaps/fMRIPrep/license, physio inconsistency); ds003768 TECHNICAL_NO_GO/exposed; ds006040 NO-GO/restricted. No external data accessed in E1–E7.

### 3. Participant-level statistical power
Small-n limitation remains: 12 discovery participants; overlapping outer-fit training universes and shared training core. E3 reports participant-level distributions, LOO influence, descriptive bootstrap CIs (seed 20261222, 10,000 resamples), and 79 effect rows with LOO sign reversals; P5 locked-test public aggregates n=5 only (EXPOSED/unavailable). No adequate-power/confirmatory claim.

### 4. Temporal redundancy and effective sample size
E4 directly contrasts A (3×1 contiguous 240) vs B (3×3 separated early/middle/late 80; 16-s histories disjoint) vs C (9×1×80 balanced rotation) at B720; all exactly 720 observations. Actual spacing/overlap and K10 ESS diagnostics reported in `TEMPORAL_BLOCK_RESULTS.csv`/`ICME_R2B_R4_E4_RESULTS.json`. Remaining limitation: shared full-record filtering/preprocessing dependence; no complete independence or causal isolation claim.

### 5. Readout complexity and regularization
E5 consolidates Arm A nested-alpha, Arm H historical 11-point sensitivity, Arm C fixed effective-df rho=0.01, P3 fixed-alpha/selected-complexity, PCA64/128 train-only controls, effective rank and alpha-boundary/near-tie frequencies. P6-D boundary denominator checks pass; E4 Arm A vs C gains agree in 8/12 NMSE gain comparisons and 7/9 NMSE interaction comparisons (disagreements listed in `READOUT_ROBUSTNESS.csv`/receipt). No rescue or post-hoc tuning.

### 6. Pretraining versus architecture
Separate pretrained/random controls in P6-C/P6-D and conventional-feature comparisons kept distinct (`comparison_domain` column). P6-C random encoders F1/F2 × 5 seeds; seeds are repeated initialization controls, not participants; J results reported with seed/participant variability. F3 EEGPT/F4 REVE remain blocked; no architecture training/new checkpoints.

### 7. NMSE, correlation and R² disagreement
E2 reports interaction-direction agreement across NMSE and correlation/R²: NMSE vs R² benefit agrees 45/45 directions, NMSE vs r agrees 42/45 (disagreements retained). E6 marginal-gain agreement: NMSE vs R² 107/108, NMSE vs r 67/108. METRIC_AGREEMENT.csv contains all rows; no selective metric presentation.

### 8. Cross-dataset preprocessing comparability
UNCHANGED BLOCKER: no external dataset comparability result. 26ch historical bridge (P2/P3/P4-B0/P5/P6-B1 bridge26) kept separate from 19ch primary/global/PCA contracts; 120-frame P4-B0 support separate from 501-frame stages. E4 uses existing 19ch feature caches only; no new feature extraction.

### 9. Practical allocation implications
E6 reports observed marginal returns N3→N6, N6→N9 and B360→B720, B720→B1440 with participant-level uncertainty and complete grids; no unsupported extrapolation, optimal recruitment claims or financial-cost assumptions. P4-B0 B360 budget-transport bridge and P5 locked-test aggregates remain distinct.

### 10. N3/N6/N9 and budget sensitivity
Complete observed 432 P6-B1 grid consolidated in E1/E6; P3/P4-B0/P5 missing N6/B360 cells explicitly marked. P6-B1 G/I and E2 decomposition include N3 vs N9; E6 adds N3→N6 and N6→N9 marginals.

### 11. Multiplicity and selective reporting
P6-B1 amended A1 exploratory classifications preserved; exact sign-flip/Holm diagnostics reproduced (10/10 primary contrasts) and remain assumption-conditional exploratory only, not gates or confirmatory FWER claims. All 207 P6-B1 contrasts, 432 conditions, 96 P6-C conditions and 28 P6-D interventions consolidated without selective omission; negative findings retained.

### 12. Observation budget versus acquisition cost
No causal budget claim; E4 fixed B720 only; B budget marginals observed from existing matrices; E4 is exploratory discovery cohort only. No financial-cost assumptions.

### 13. Reproducibility and implementation fidelity
Frozen Task 0 spec/E4 manifest/config + repair record; E4 synthetic 49/0; qualification 178/0 (historical P6-B1 parity + independent sklearn + independent inner selection); production complete; independent complete replay 16739 checks/0 failures with max prediction abs diff 2.147e-07, max metric abs diff 3.331e-16. All scripts/receipts public-safe; private predictions excluded from Git; failed attempts preserved/counted.

## Adverse findings and unresolved concerns (retained)

- E4 Arm A vs Arm C NMSE gain direction disagreements: 4 (of 12 gain comparisons); interaction direction disagreements: 2 (of 9): `common_reference_nmse|A-B|C1_ordered|A` A=-0.0069, C=0.0005; `common_reference_nmse|A-C|C2_ordered|A` A=0.0087, C=-0.0050; `common_reference_nmse|A-C|F1_ordered|A` A=0.0035, C=-0.0051; `common_reference_nmse|B-C|C2_ordered|A` A=0.0109, C=-0.0010; `common_reference_nmse|A-B|C2|A` A=0.0046, C=-0.0045; `common_reference_nmse|A-B|F2|A` A=0.0014, C=-0.0038
- E4 condition means (Arm A): A C1=0.9838, B C1=0.9907, C C1=0.9574; gains A-B=-0.0069, B-C=0.0333, A-C=0.0265. Effect signs vary by representation/arm; no complete causal isolation.
- E2 primary I components (B1440 Arm A) show scale mismatch and correlation terms can partially cancel; e.g., C2: total=-0.0391, bias=-0.0007, scale=-0.1510, corr=0.1126; F1: total=-0.0475, bias=-0.0217, scale=-0.0522, corr=0.0263; F2: total=-0.0419, bias=-0.0160, scale=-0.0695, corr=0.0436; M1: total=-0.0419, bias=-0.0117, scale=-0.1213, corr=0.0911; M2: total=-0.0605, bias=-0.0168, scale=-0.1544, corr=0.1107
- E2/E6 metric direction disagreements: E2 NMSE vs r 42/45; E6 NMSE vs r 67/108. Correlation/R² and NMSE are not interchangeable.
- E3 79 effect rows show LOO sign reversals or zero sensitivity; influential participants are reported by sorted anonymized rank, no exclusions.

## Preserved external/technical blockers (ICME-R2A and prior)

- MULTI-CLARID ds005795 three pilots remain technical-only (pilot_A B720 support NO_GO; pilot_B/C TECHNICAL_BLOCKED on EEG reference/dummy-volume/preprocessing provenance); no fieldmaps (0/670), no fMRIPrep/FSL/ANTs/FreeSurfer/license/container; physio TSV structural inconsistency fail-closed; no BOLD/ROI/EEG–BOLD work.
- Development CLOSED; former locked test EXPOSED/unavailable; P5 public-safe aggregates only; P4 NATVIEW excluded; ds003768 TECHNICAL_NO_GO; P4-S0 ds006040 NO-GO; P7-A2-R combined BCG defect unresolved; P7-A2-E NOT READY/NOT AUTHORIZED; F3/F4 blocked; ACM MM isolated.


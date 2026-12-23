# ICME-R11E Task 3 — ds003768 Exposed-Pilot Recovery Evaluation

**Decision:** `NO_ADDITIONAL_DATASET_QUALIFIED; P7_DIAGNOSTIC_DEFECT_SEPARATED_FROM_PREPROCESSING_QUALITY; EXPOSED_PILOTS_PRESERVED; NO_NEW_SIGNAL_PAYLOAD`.

## 1. Scope and source comparison
- Reused the three existing P7A1A exposed technical pilots (`pilot_A/B/C`, permanently ineligible for untouched evaluation) from the pinned OpenNeuro `ds003768` v1.0.13 snapshot (commit `a3b1ccbc491ab764618bda8611311eb710ebbe38`; paper cites v1.0.0). No new signal payload was acquired.
- Source-derived NeuroSync-style branch (`obs3`): raw BrainVision 5000 Hz INT16 common 20 channels (standard19 + Oz, verified exact label/index mapping), MNE 1.13.2 `GradientRemover` window `(10,11)` at 5000 Hz, 5000→500→200 Hz MNE resampling, QRS, MNE `apply_pca_obs(n_components=3)` BCG, average reference, 0.5–45 Hz 4th-order zero-phase filter, MNE FastICA automatic cardiac/ocular component rules (≥0.80 ECG / ≥0.85 Fp1−Fp2, at most one each/two total), fixed frozen gates (gradient ratio ≤0.10; BCG ratio ≤0.30 and INPS ≥4.0; channel/neural QC; B360 N3≥120 contiguous frames).
- Alternative comparator (`ssp2`): identical pipeline except MNE `compute_proj_ecg` rank-2 SSP (`reject=None`) instead of OBS3; this is the validated historical primitive, not the full historical P7 OBS4+EOG-SSP pipeline. Historical P7 metrics are quoted separately from preserved public/private P7 records.

## 2. Repairs during evaluation (preserved attempts; no threshold relaxation)
- `attempts_ds003768_*_v1_before_repair001.*`: v1 SSP2 arm omitted `reject=None`; MNE default 50 µV epoch rejection dropped all ECG epochs and produced zero projectors. Repaired to `reject=None` matching Task2. v1 also exposed that cleaned average-referenced QC could mask a flat raw channel.
- `attempts_ds003768_*_v3_label_mismatch_before_repair003.*`: v2 branch-dispatch typo preserved (`attempts...v2_branch_typo...`), then v3 revealed `COMMON` label order did not match selected standard19 indices. Fixed to `STD19+['Oz']` with a runtime VHDR label/index equality assertion. Artifact metrics were unchanged, but channel/raw diagnostics were mislabeled. Final v4 script/config/results are `r11e_ds003768_evaluate.py`, `R11E_DS003768_FROZEN_CONFIG.json`, `R11E_DS003768_EXPOSED_PILOT_EVALUATION.json`.

## 3. Final v4 exposed-pilot results
| Exposed pilot | Arm | Gradient ratio | BCG ratio / INPS | Raw integrity | Channel/neural QC | Support longest frames | All gates |
|---|---|---:|---:|---|---|---:|---|
| pilot_A | obs3 | 0.08769 | 0.16402 / 4.5139 | pass | pass (0 bad) | 168 | **PASS** |
| pilot_A | ssp2 | 0.00939 | 0.14763 / 7.8537 | pass | pass | 109 | FAIL support |
| pilot_B | obs3 | 0.06054 | 0.17932 / 3.3775 | **FAIL: raw flat T8** | cleaned pass (0 bad) | 65 | FAIL (defect + BCG INPS + support) |
| pilot_B | ssp2 | 0.00543 | 0.15683 / 9.4591 | **FAIL: raw flat T8** | cleaned pass | 65 | FAIL (defect + support) |
| pilot_C | obs3 | 0.04572 | 0.17442 / 2.4558 | pass | pass | 136 | FAIL BCG INPS |
| pilot_C | ssp2 | 0.04164 | 0.16307 / 10.1902 | pass | pass | 136 | **PASS** |

- Historical P7 OBS4+EOG-SSP public summary had all three pilots failing cardiac gates (evoked template ratio 0.509–0.648 >0.30; INPS 2.14–2.71 <4.0), pilot_B flat T8 (required19 not good), and longest support 115/0/238 frames (B720 N3=240 failed; B360 N3=120 also below for A/B). Thus source-derived OBS3 improves pilot_A to all-gate pass and improves provisional BCG suppression, but neither arm passes all three exposed pilots.
- **Separation:** pilot_B raw flat T8 is a diagnostic participant/channel defect (present in raw EDF before average reference; P7 also saw it), not an OBS3/ICA/SSP preprocessing-quality failure. Pilot_C OBS3 BCG harmonic-power failure (INPS 2.456) is a preprocessing/eligibility limitation; SSP2 passes pilot_C while OBS3 passes pilot_A, so pipeline choice matters and no single arm clears all pilots.
- Conclusion: ds003768 is **not qualified**; no cohort acquisition triggered. All three exposed pilots remain permanently exposed/ineligible for untouched evaluation.

## 4. Alternative resting runs (metadata-only, prospective)
Inventory metadata-only audit (`R11E_TASK3_DS003768_ALTERNATIVE_RUN_POLICY.json`): 33 participants, 2 resting runs per participant (`run-1`, `run-2`), 66 EEG rest runs total; existing pilots used run-1 for the three selected participants. Any future alternative-run qualification is predeclared to use **rest run-2 for all participants** under deterministic participant ordering, with the same frozen gates and no signal-driven run selection; the three pilot participants remain exposed regardless of run. No run-2 signal was accessed in R11E.

# P7-A1a — Scientific / Technical Decision

## Final decision

**`TECHNICAL_NO_GO`**

This decision is assigned under the frozen P7-A1a decision rule. Multiple hard immutable technical criteria fail; this is not a scientific falsification of the external cohort or of EEG-to-BOLD prediction, and no model fitting, prediction, EEG foundation-model extraction, real DiMo target generation, EEG–BOLD association, evaluation-outcome access or cohort-wide acquisition was performed. The three pilot participants are technical-pilot exposed and permanently ineligible for untouched external evaluation.

## Hard immutable criteria failures (decision basis)

| Criterion | Frozen requirement | Observed result across pilot_A / pilot_B / pilot_C | Status |
|---|---|---|---|
| Real cardiac/BCG correction | cardiac-locked evoked-template RMS ratio post/pre ≤0.30 | **0.5086 / 0.5801 / 0.6478** (V2 official `compute_proj_ecg` rank-1 ECG SSP) | **FAIL all three** |
| Required-19 channel QC | all required 19 exact channels present and non-bad; no interpolation | pilot_A pass, **pilot_B FAIL: 1 bad required-19 channel constant/flatline (`std=0`, RMS=0 µV)**, pilot_C pass | **FAIL** |
| Contiguous valid support | every run longest contiguous valid ≥240 frames AND total valid ≥240 | A: 115 contiguous / 228 total; B: 0 / 0; C: **238** contiguous / 256 total | **FAIL all three** |
| Frozen v1 synthetic BCG reference | cardiac residual ≤0.25 AND neural retention ≥95% | Frozen v1 `apply_pca_obs(n_components=4)` failed neural retention (~0.345 < 0.95) as recorded before V2; V2 replacement passes all 7 synthetic fixtures but had no fresh post-payload authorization and fails real cardiac criterion above | **Hard evidence failure (v1); V2 does not rescue** |
| Full real fMRI preprocessing | required for `PILOT_TECHNICALLY_QUALIFIED_FOR_COHORT_GATE` within caps | Not executed: no task-local fMRIPrep/FSL/ANTs/FreeSurfer container/binaries; container >2 GB source cap; measured as PARTIAL with exact additional work | Not PASS (partial); with hard failures decision is NO_GO, not partial |

## Criteria that passed / were independently verified

- Exact 31-object allowlist / 836,738,141 B acquisition with checksum/size/role-boundary verification before and after transfer; independent fresh recomputation PASS.
- Raw EEG sampling 5000 Hz, exact 32 channels (30 EEG + EOG + ECG), finite data, units/resampling synthetic checks (10 Hz retention error 1.265e-5, 150 Hz alias ratio 1.006e-5, bitwise repeat, unit error 0), real resampling finite and trigger-time residual ≤2.5 ms.
- Gradient AAS criterion: ratios 1.28e-4 / 1.41e-4 / 6.72e-4 all ≤0.10; official implementation; no filter substitute.
- QRS average pulse 55.4 / 70.4 / 88.1 BPM all within 40–160 BPM; exploratory short-RR anomaly documented.
- EOG SSP synthetic blink reduction 0.99902 with neural retention 0.99977; one projector per real run, no average-reference change; real correlation reductions reported.
- Synchronization gate PASS all three runs: 286 R128 = 286 BOLD volumes, TR 2.1 s, unique increasing markers, max jitter 0/0/1 sample, max mapping residual 0/0/2.4 ms ≤2.5 ms, no dummy-volume invention; undocumented dummy provenance limitation recorded.
- All seven synthetic fixtures pass under documented V2 (with v1 failure preserved); spatial transform centroid error 0.000575 voxel; ordered DiFuMo-64 synthetic recovery relative error 9.04e-7; no real DiMo target generated.
- Actual BOLD/T1w/fieldmap geometry/affine/volume/TR/finite checks complete; fieldmap SDC usability not established, so no SDC invented; full real fMRIPrep preprocessing not executed (PARTIAL).
- Resource caps respected: payload 836,738,141 B ≤2 GB; source/dependency 460,380,201 B apparent ≤2 GB; storage ~1.34 GB apparent / 2.3 GiB block ≤20 GB; CPU conservative 1.00 core-hour ≤24; GPU 0; checkpoints 0; no shared-env edits.
- Independent verification script reports verification **PASS** (checks/failures recorded in `P7A1A_VERIFICATION_RECEIPT.json` and `P7A1A_INDEPENDENT_VERIFICATION_REPORT.md`); verification PASS means implementation/hash/arithmetic/privacy/report consistency, not technical qualification.

## Decision rule application and governance note

The frozen rule mandates `TECHNICAL_NO_GO` if **any** hard immutable criterion fails (cardiac ratio >0.30, required-19 bad/flatline channel, any run longest contiguous valid support <240). Those failures are observed; therefore neither `PILOT_TECHNICALLY_QUALIFIED_FOR_COHORT_GATE` nor `PARTIAL_TECHNICAL_QUALIFICATION` is permitted, and no GO is manufactured.

Frozen pre-payload protocol/config/source-audit bytes remain preserved. Post-payload Amendments V1 (implementation repairs) and V2 (BCG implementation replacement, no fresh researcher authorization recorded) are transparently documented; no threshold, budget, participant rule, role boundary or scientific contract was relaxed, and no V3 post-outcome tuning was performed. The decision is `TECHNICAL_NO_GO` under both frozen v1 (synthetic BCG retention failure) and documented V2 diagnostics (real BCG failure), independently of the channel-flatline and support failures. All failed attempts/receipts are preserved; no later stage is authorized automatically. **STOP after P7-A1a closeout.** Proposed remediation/P7-A1b scope is in `P7A1A_NEXT_STAGE_PROPOSAL.md` and is **NOT AUTHORIZED**.

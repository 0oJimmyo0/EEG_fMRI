# T1-P — Synthetic verification report

## Scope and result

This is a code/protocol preparation verification, not a scientific experiment. No real EEG, BOLD, feature-cache arrays, pretrained checkpoints, development targets or locked-test data were loaded. No cluster job was submitted, no GPU was allocated, and no dependency was installed.

**Synthetic verification: PASS for the checks listed below. Real-data execution readiness: NO-GO.** The runner is intentionally synthetic-only; source/cache manifest checks and independent real prediction replay remain future gates.

## Tested implementation

- `pilot/transfer/t1/core.py`: scan/role/dimension guards, official BA Butterworth + `filtfilt` operators, impulse-derived guard, common support, nonwrapping shifts, grouped folds, train-only scales, complete-scan metrics, Ridge/Himalaya helpers, result-size enforcement.
- `pilot/transfer/t1/runner.py`: nested participant-grouped readout, F1–F8, all four Q operators, per-fold conventional-reference selection, native-fit-then-filter and fixed-native-hyperparameter controls, aligned-train/shifted-evaluation controls, outer-training mean reference. It exposes synthetic mode only.
- `pilot/transfer/t1/test_core.py`: synthetic unit and integration checks; temporary prediction archive is reopened using `allow_pickle=False` and independently rescored.

## Reproduction command and environment

Run from the T0 branch repository root:

```bash
T1_HIMALAYA_SOURCE=.work/upstream/himalaya \
PYTHONPATH=pilot/transfer/t1:.work/upstream/himalaya \
python -m unittest discover -s pilot/transfer/t1 -p 'test_*.py' -v
python -m py_compile pilot/transfer/t1/core.py pilot/transfer/t1/runner.py pilot/transfer/t1/test_core.py
```

The verified clean official Himalaya source is v0.4.11 / commit `8d7a5218081c611ca56687f5d9e466845005744e`; it was imported from its checkout, not installed. Runtime: Python 3.11.4, NumPy 2.4.2, SciPy 1.17.0, scikit-learn 1.8.0, Himalaya 0.4.11. Module locations were checked; Himalaya resolved to the pinned checkout. Source revision and clean status are checked in code before importing Himalaya.

The shell emitted an ACCRE Lmod warning from `StdEnvACCRE/2023.lua` (`check_vm` undefined). Tests still ran to completion using the reported Python/module paths. No shell configuration or environment was changed. This warning must be resolved or explicitly dispositioned before real execution.

## Verification evidence

The final scoped unit/integration suite contains 19 tests, including a full synthetic F1–F8 × Q0/Q0.15/Q0.10/Q0.05 integration through the production runner. The synthetic records use 12 participant groups, 567 frames, 64 target dimensions and deliberately small feature dimensions. The smoke grid is two alpha values and three/four small deterministic gamma candidates; it is intentionally not the real-data 11-alpha/64-gamma search. Full-suite runtime was **204.2 seconds** on the current CPU environment. This is a measurement of this synthetic suite only, not a throughput estimate for real feature dimensions. `py_compile` completed after the suite.

Checks covered:

- Exact transfer-function Butterworth coefficients and forward/backward response against SciPy; no SOS substitution.
- Synthetic impulse-derived radii and common 501-frame support; constant/identity behavior and scanwise, nonwrapping shifts.
- P0 participant-grouped outer split provenance and disjointness; inner grouped splits are materialized from outer-training IDs only.
- Role, duplicate identity, frame shape, feature/target alignment and invalid metric-scale rejection.
- Train-only per-ROI target scaling; independent MSE/NMSE/RMSE/R²/correlation/bias/variance/spectral calculations and participant/scan weighting.
- Single Ridge parity with independent scikit-learn, tied-penalty equivalence, block-weighted banded Ridge reference and group specificity.
- Pinned Himalaya import origin/revision, deterministic gamma construction path and the four-item solver return contract when fitting an intercept.
- Direct-Q versus native-fit-then-filter identity parity; Q-specific scale estimation for the filtered pathway.
- Synthetic cases where a target transformation preserves ranking, changes ranking, or changes ranking through residual spectral composition.
- All-family/operator runner integration, inner-selected conventional reference, fixed-native hyperparameter sensitivity, timing controls, serialization cap, and rejection of a real-data CLI mode.
- Synthetic saved-prediction archive round-trip with `allow_pickle=False`, followed by independent recomputation of normalized MSE and raw MSE.

No synthetic metric is presented as evidence for the scientific hypothesis.

## Failed checks and repairs

See `TRANSFER_T1_REPAIR_LEDGER.md`. Confirmed implementation issues were given a failing synthetic regression before correction. The most consequential was pathway-B scaling: `Q(prediction)` had initially been normalized using native-Y variance. The corrected code estimates normalization from Q-transformed outer-training targets, as required for scoring against QY. The earlier invalid synthetic metrics were discarded. No real result was affected because none had been generated.

Additional failures were an incorrect assumption about the pinned Himalaya solver's return arity, a missing runner dependency caught by integration, and test expectation issues (shape/arithmetic/dict comparison); these were repaired and the full suite was rerun.

## Audit coverage and limits

| Area | Status | Evidence/limit |
|---|---|---|
| Official source inspection | PASS for target filter and Himalaya solver APIs | Pinned clean source revisions and source paths listed in `TRANSFER_T1_SOURCE_MAP.md` |
| Synthetic operator/math/readout tests | PASS | 19 tests, full family/operator synthetic integration |
| Real feature identity/checksum checks in this stage | NOT RUN | Prohibited by T1-P; future launch must verify sealed cache manifests before any reads |
| Real cohort split file and ROI manifest | NOT reopened | Uses P0 manifest digest and source; fresh private seal required |
| Real-data training/evaluation | NOT RUN | No real-data loader and no authorization |
| Saved real prediction replay | NOT RUN | Synthetic NPZ replay passed; real archive and independent verifier still need implementation/audit |
| Resource profile for full features/grid | NOT MEASURED | 177.5 seconds is only the deliberately small synthetic integration suite |
| Cluster environment | WARNING | Lmod `check_vm` initialization warning remains unresolved |
| Scientific hypothesis | NOT TESTED | Synthetic tests verify calculations only |

## Reproducibility hashes

The machine-readable code/config/test hashes and test-log digest are recorded in `TRANSFER_T1_SYNTHETIC_RECEIPT.json`. The receipt describes only this synthetic test set; it is not a real-data launch receipt. Any change to code or configuration invalidates it and requires fresh scoped verification.

## T1-R scoped verification (December 15, 2026)

T1-R expands this report without invalidating or rewriting T1-P history. The final T1-R run and readiness receipt bind the current implementation and configuration.

| Area | T1-R status | Evidence / limit |
|---|---|---|
| Training-only cache contract and integrity | PASS | Read-only preflight validated the historical role digest and cache/source/feature receipts before loading 15 authorized training scans; 12 participants, five base feature families, 567 aligned rows, 64 ROIs, finite values, registered ROI and trigger/frame order. Private IDs/hashes remain local. |
| Development/test arrays | NOT ACCESSED | Role identifiers were checked only to enforce the allowlist and participant disjointness; no development or locked-test signal/cache arrays or targets were opened. |
| Native timing controls and screening arithmetic | PASS after regression | Q0 timing controls use the native fitted model and Q0 training scale; screening uses participant-macro `G`; participant-wise relative improvements remain descriptive. |
| Strict cohort/endpoint coverage | PASS after regression | Exact 12 participant / 15 scan / 4 fold / 501 frame / 64 ROI contract; duplicate, missing and unexpected endpoints are rejected. |
| Multi-scan integration, archive, replay and resume | PASS after final full suite | Synthetic 12-person / 15-scan case includes repeated scans per participant, fold isolation, candidate selection, immutable fold replay and resume. All summary metrics and screening are independently reconstructed. |
| Solver parity at real feature dimensions | PASS for measured subset | F2 reused-SVD Ridge vs scikit-learn maximum prediction difference `5.29e-14`; F7 Himalaya subset score maximum difference `5.83e-13`, same selected gamma/alpha. Full gamma-alpha grid timed out and is not claimed as end-to-end parity-tested. |
| Environment and ACCRE warning | PASS with documented warning | Actual batch probe verified project-local package origins, clean pinned Himalaya, empty CUDA and one numerical thread; Lmod `check_vm` warning remains but was nonfatal in the tested environment. |
| T1-E real scientific fitting | NOT RUN | No real EEG–BOLD correspondence was used in model fitting, candidate selection or evaluation. Readiness decision is NO-GO under the current eight CPU-hour cap. |

**Final T1-R verification:** `py_compile` succeeded for all implementation and test modules; `bash -n` succeeded for both Slurm scripts; `python -m unittest test_core test_t1r -v` passed **38 tests in 117.623 seconds**. Tests include the full synthetic multi-scan runner/archive/resume/replay, data-role denial before array decoding, traversal/symlink/cache/ROI guards, execution gate, dependency fingerprint, cumulative allocation accounting including requeues, exact endpoint rejection, known-metric calculations, and official/reference solver parity. The Lmod warning was emitted by the shell; it did not change test exit status or package origin. Test execution used one numerical thread, zero GPU, and no real-data scoring.

The final command, test count/runtime, source/config/dependency hashes and NO-GO receipt state are recorded in `TRANSFER_T1_READINESS_RECEIPT.json` after final verification.

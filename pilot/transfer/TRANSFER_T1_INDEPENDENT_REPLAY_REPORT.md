# T1-R independent replay design and evidence

## Verifier independence

`pilot/transfer/t1/verify_archive.py` reads only the private immutable archive and does not import runner summary or metric functions. It independently reapplies the pinned fifth-order BA Butterworth/filtfilt operator per scan; reconstructs Q-specific means/variances using stored outer-training targets and support 33–533; recomputes raw/normalized MSE, RMSE, Pearson correlation, both explicit R² variants, target/residual/prediction variance and bias; aggregates scans within participants, then equally across participants; reconstructs the primary difference-in-differences and the prespecified screening ratios/counts; and replays selected alpha, gamma and inner-selected conventional family from archived candidate scores.

The NPZ archive uses numeric arrays only and is opened with pickle disabled. It stores predictions in native full-scan order or, for shifted controls, exact 501-frame indices. Metadata binds each record to fold, participant/scan, family, operator, pathway, ordered ROI names, selected hyperparameters and code/config/cache hashes. Completed folds are immutable and require exact expected endpoint/scan coverage plus successful independent replay. Resume verifies the archive identity, byte hash, completion state, split, finite arrays and replays it again before skipping computation.

## Synthetic verification status

The integration test constructs 12 anonymous participants and 15 scans, including three participants with two scans, runs the real runner API on synthetic inputs/targets, checks grouped folds, candidate selection, exact coverage, prediction archiving, interruption/resumption and independent replay. The independent calculations have synthetic known-output tests, and reference Ridge/Himalaya parity tests include tied/near-tied selection cases. After the R-20/R-22 replay repairs and all current code changes, the complete suite passed **38 tests in 117.623 seconds**. The replayed scan endpoints include the required 64-element per-ROI error vectors; aggregate summaries independently reproduce temporal metrics, spectral metrics and screening outputs. The test run performs a full synthetic archive/replay and a resume pass.

## Scientific-result status

No real EEG–BOLD prediction artifact exists from T1-R. No representation, cutoff or pathway was compared using actual paired outcomes. This document reports implementation properties and synthetic checks only.

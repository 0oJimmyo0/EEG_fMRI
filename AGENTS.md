# EEG-fMRI repository execution rules

Before editing or running experiments, read [pilot/SELF_AUDIT_PROTOCOL.md](pilot/SELF_AUDIT_PROTOCOL.md), [pilot/BASELINE_FIDELITY_GATE.md](pilot/BASELINE_FIDELITY_GATE.md), and [FAST_TRACK.md](FAST_TRACK.md). These rules apply throughout this repository.

- Official README-first: pin original paper-linked code, follow original setup, preprocessing, weights, training and inference as closely as authorized. Preserve clean upstream; document each necessary deviation; never silently replace official code.
- Every change requires fresh scoped self-audit. Code/config/dependency/checkpoint/data changes invalidate affected prior audit receipts and results until verified. No training or acceptance with stale/missing receipts. Implement and test enforceable gates as specified in SELF_AUDIT_PROTOCOL.md; until then block launches except authorized audit checks.
- Verify actual loaded tensor values, feature model identity, source/target alignment, native parity, training steps, independent metrics and leakage controls. Regression-test each confirmed bug before fixing; preserve historical artifacts and failures.
- Current authorized scope is F0 audit/correct P0 within existing approved cap. Do not launch P1, innovation, new cohort processing or locked evaluation. Do not weaken guards to reproduce official split.
- Report blockers, exact deviations, audit coverage and test outcomes; sync only public-safe verified artifacts. Keep private data, checkpoints, IDs and credentials out of commits.

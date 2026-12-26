# EEG-fMRI repository execution rules

## Required skill activation

Use $source-driven-development throughout implementation and $verification-before-completion after every implementation task. Use $systematic-debugging whenever a verification check fails or experimental results deviate from expectations.

Every implementation must be verified against the approved research plan and official reference implementation. Do not silently modify experimental methodology or proceed to subsequent tasks until the relevant verification checks pass.

Never equate successful execution with methodological correctness.

Include these instructions explicitly in every future implementation and experiment prompt. Read the corresponding installed skill instructions before applying them; if a required skill is unavailable, report the blocker rather than claiming it was used. Existing research permissions and audit gates remain unchanged.

Before editing or running experiments, read [pilot/SELF_AUDIT_PROTOCOL.md](../../pilot/SELF_AUDIT_PROTOCOL.md), [pilot/BASELINE_FIDELITY_GATE.md](../../pilot/BASELINE_FIDELITY_GATE.md), and [FAST_TRACK.md](../../FAST_TRACK.md). These rules apply throughout this repository.

- Official README-first: pin original paper-linked code, follow original setup, preprocessing, weights, training and inference as closely as authorized. Preserve clean upstream; document each necessary deviation; never silently replace official code.
- Every change requires fresh scoped self-audit. Code/config/dependency/checkpoint/data changes invalidate affected prior audit receipts and results until verified. No training or acceptance with stale/missing receipts. Implement and test enforceable gates as specified in SELF_AUDIT_PROTOCOL.md; until then block launches except authorized audit checks.
- Verify actual loaded tensor values, feature model identity, source/target alignment, native parity, training steps, independent metrics and leakage controls. Regression-test each confirmed bug before fixing; preserve historical artifacts and failures.
- Current authorized scope is F0 audit/correct P0 within existing approved cap. Do not launch P1, innovation, new cohort processing or locked evaluation. Do not weaken guards to reproduce official split.
- Report blockers, exact deviations, audit coverage and test outcomes; sync only public-safe verified artifacts. Keep private data, checkpoints, IDs and credentials out of commits.

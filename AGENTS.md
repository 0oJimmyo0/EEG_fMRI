# EEG-fMRI repository execution rules

## Required skill activation

Use $source-driven-development throughout implementation and $verification-before-completion after every implementation task. Use $systematic-debugging whenever a verification check fails or experimental results deviate from expectations.

Every implementation must be verified against the approved research plan and official reference implementation. Do not silently modify experimental methodology or proceed to subsequent tasks until the relevant verification checks pass.

Never equate successful execution with methodological correctness.

Include these instructions explicitly in every future implementation and experiment prompt. Read the corresponding installed skill instructions before applying them; if a required skill is unavailable, report the blocker rather than claiming it was used. Existing research permissions and audit gates remain unchanged.

Before editing or running experiments, read [pilot/SELF_AUDIT_PROTOCOL.md](pilot/SELF_AUDIT_PROTOCOL.md), [pilot/BASELINE_FIDELITY_GATE.md](pilot/BASELINE_FIDELITY_GATE.md), and [FAST_TRACK.md](FAST_TRACK.md). These rules apply throughout this repository.

- Official README-first: pin original paper-linked code, follow original setup, preprocessing, weights, training and inference as closely as authorized. Preserve clean upstream; document each necessary deviation; never silently replace official code.
- Every change requires fresh scoped self-audit. Code/config/dependency/checkpoint/data changes invalidate affected prior audit receipts and results until verified. No training or acceptance with stale/missing receipts. Implement and test enforceable gates as specified in SELF_AUDIT_PROTOCOL.md; until then block launches except authorized audit checks.
- Verify actual loaded tensor values, feature model identity, source/target alignment, native parity, training steps, independent metrics and leakage controls. Regression-test each confirmed bug before fixing; preserve historical artifacts and failures.
- Current authorized scope is F0 audit/correct P0 within existing approved cap. Do not launch P1, innovation, new cohort processing or locked evaluation. Do not weaken guards to reproduce official split.
- **Scoped ACM MM NeuroPlatonic exception, MM-2A.2 only (approved 2026-12-14 by the researcher and repository owner):** the ACM MM worktree may acquire and CPU-inspect only the exact existing private 17-object NATVIEW allowlist for the previously selected single development participant's matched 600-second Inscapes EEG–fMRI run (129,120,194 provider-listed bytes). Before transfer, verify current provider revision and exact allowlist, NITRC/INDI registration and noncommercial research-use basis, any institutional/HRPP determination or approval applicable to this study, an ACCRE-approved host and destination with quota, and a fresh scoped audit receipt. Limits: <=20,000,000,000 decimal cumulative transfer bytes, <=50,000,000,000 decimal additional storage, one participant/run/dataset, CPU-only inspection, zero GPU-hours. No other dataset/recording/participant, stimulus archive, checkpoints, inference, training, alignment/retrieval experiment, or Slurm job. This exception expires at MM-2A.2 completion or 30 calendar days after approval, whichever comes first. It does not alter ICME or ICML permissions, baseline-fidelity requirements, the five locked NeuroBOLT test participants, other locked artifacts, privacy/licensing rules, cluster policies, source-fidelity requirements, or executable guards. If any precondition is unresolved, do not transfer or inspect signals.
- Report blockers, exact deviations, audit coverage and test outcomes; sync only public-safe verified artifacts. Keep private data, checkpoints, IDs and credentials out of commits.

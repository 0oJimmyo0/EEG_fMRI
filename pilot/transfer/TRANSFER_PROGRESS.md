# Transfer Project Progress & Recovery Log

## Current Research Objective
D0 systematic failure diagnosis and second-round literature review for the EEG–fMRI ICME/ICML track is **COMPLETE**. The recommended direction is **Direction A refined**: data- and adaptation-dependent cross-modal transfer (does EEG foundation-model pretraining provide BOLD-prediction benefit beyond conventional physiological features and architecture-matched scratch, under matched readout/adaptation and paired-supervision budgets, with justified noise-ceiling/confound controls). D1 is recommended **GO only** after separate authorization and mandatory fidelity gates; D0 authorizes no new experiment.

## Current Stage & Status
- **Stage:** D0 **COMPLETE & VERIFIED** (literature review, historical evidence recovery, training-recipe audit, T1 retrospective regularization audit, research-gap assessment, proposed plan).
- **Active Branch:** `codex/t0-transfer` (draft PR #3, https://github.com/0oJimmyo0/EEG_fMRI/pull/3).
- **Active Worktree:** `.work/t0-transfer/`.
- **T1-E base local commit:** `6b408602594933d9f7d6b317699827649b6b4d3a`; D0 commits were added on top of this base (run `git log --oneline -10` and `git log --oneline origin/codex/t0-transfer..HEAD`).
- **Remote tracking commit (last synchronized):** `afd7f44f6213c943e150f408f61b54a3bec7a429` (`origin/codex/t0-transfer`).
- **Scientific decisions:** T1 target-processing sensitivity direction **RETIRED**; GCPRA **RETIRED**; privileged-fMRI direction **PAUSED** (direct downstream adaptation never run); **D0 recommendations:** primary project = Direction A refined; Direction C as mandatory controls/aim; Direction B as sub-aim/calibration condition; Direction D deferred; D1 recommendation **GO conditional on separate authorization/fidelity gates**.

## Completed D0 Tasks & Deliverables
All public-safe deliverables under `pilot/transfer/`:

1. `DIAGNOSIS_ROUND2_LITERATURE_REVIEW.md` — 14/14 candidate references verified as peer-reviewed + official public code (with caveats), 9 additional approved peer-reviewed+code papers, 12 context/novelty-threat entries, themes A–F, novelty implications, verification gaps.
2. `DIAGNOSIS_HISTORICAL_EVIDENCE_MATRIX.md` — chronological experiment matrix, competing failure explanations A–H with 8 required fields each, underfit/overfit/domain-shift distinctions, corrections/invalidations, provenance summary.
3. `DIAGNOSIS_TRAINING_RECIPE_AUDIT.md` — recovered recipes for NeuroBOLT/UnEBOLT/CBraMod/LaBraM, official-vs-actual deviation table, smoke-vs-scientific determination, convergence/gradient evidence, full-12 joint-64 gate = **ABSENT/unstarted**, proposed diagnostic controls.
4. `DIAGNOSIS_T1_REGULARIZATION_AUDIT.md` — exploratory retrospective audit: alpha/gamma selection, feature-space structure, prediction quality, exact F1 vs F5 NMSE-vs-r decomposition.
5. `DIAGNOSIS_RESEARCH_GAP_MATRIX.md` — gap map G1–G9 and assessment/ranking of Directions A–D.
6. `DIAGNOSIS_PROPOSED_RESEARCH_PLAN.md` — refined D1–D4 roadmap, minimal experimental matrix, controls, data/compute, verification gates/stopping criteria, explicit D1 GO recommendation.
7. `DIAGNOSIS_SOURCE_MANIFEST.json` — verified literature metadata/revisions/URLs, repository state, artifact references, D0 implementation/runtime, verification status.
8. `DIAGNOSIS_VERIFICATION_REPORT.md` — fresh verification commands/results, synchronization blocker, limitations.
9. `pilot/transfer/d0_diagnosis/t1_regularization_audit.py`, `verify_d0_diagnostics.py` — standalone diagnostic and invariant-verification code (does not modify `pilot/transfer/t1/`).
10. `TRANSFER_PROGRESS.md` — this recovery log.

Private D0 outputs (not committed): `.work/runs/t1-transfer/diagnosis-round2/t1_{selection,prediction,feature}_diagnostics.json`, `feature_diag.log`, `d0_verification_log.txt`; scratch recovery reports under `.work/runs/t1-transfer/diagnosis-round2/scratch/`.

## T1-E Prior Completed Work (preserved, not rerun)
- T1-E training-partition target-processing sensitivity experiment complete/verified: 4 outer folds, 12 participants, 15 scans, 8 families, 4 operators, 501 common frames × 64 ROIs; independent archive replay PASS (2e-10); 41-test suite and gates passed; `128.67/140.0` CPU-h reserved ledger, actual consumed ~60.15 CPU-h, 0 GPU-h, ~584 MiB private output.
- T1 results: primary DID `+0.012329` (bootstrap `[+0.000659,+0.026101]`) FAIL `.02`; F7 vs F1 Q0 `G=-0.94%` (5/12) and Q0.05 `-1.94%` (3/12) FAIL; direct vs native-then-filter `G=-1.87%` to `-3.97%` all FAIL; timing controls collapse NMSE to `1.03–1.14`. Direction RETIRED.

## Main D0 Findings
- **T1 archives/arithmetic verified:** D0 recomputation matches published `summary.json` NMSE within `4.44e-16` and Pearson r within `1.67e-16`; all 128 selection curves replay exactly; all four fold SHA-256 match.
- **T1 regularization:** selected alphas are interior (`1/10/100`; never `1e-7/1e3`), single-family curves moderately sharp; banded-ridge global `(gamma, alpha)` selection is very flat/unstable (`5–44/704` candidates within 1%; best-to-second gap `≤0.090%`); F3 selected `gamma≈[1,0]` in every fold/operator and reproduces F1 predictions to `1.7e-14`; F7/F8 band power dominates, covariance near zero, pretrained/random block weights unstable across folds; gamma grid has no exact zeros.
- **T1 prediction quality:** heavy shrinkage (prediction variance 2–7% of target; sd ratio .13–.26; calibration slopes >1; held-out R² .0085–.0721); F1/F5 near-identical NMSE but r difference explained exactly by shrinkage/covariance/bias² compensation (`ΔMSE = ΔVar(p) − 2ΔCov + ΔBias²`, identity verified `<1e-16`; F5 lower r in 63/64 ROIs at Q0 but lower per-ROI bias²).
- **Feature structure:** band power extremely low-rank (PR ~7.3 of 520 dims); all blocks far below nominal rank; pretrained CBraMod raw feature amplitude tiny (~0.183 total variance vs 310 band power), standardized to unit variance; ~18% of pretrained CBraMod feature variance linearly predictable OOF from conventional features; band power/covariance share a strong low-rank subspace.
- **Historical training audit:** full-12 joint-64 supervised reference **never run**; NeuroBOLT/LaBraM ICME supervised runs are 4-epoch/568-update smokes with custom wrappers; NeuroBOLT 4-person bridge (30 ep), UnEBOLT 4-person bridge (20 ep), CBraMod C2–C4 (50 ep) are scientifically trained partial 4-person bridges with documented deviations; NeuroBOLT 12-person scaling is scalar Thalamus only (`.277→.334`, confounded/single-seed); CBraMod C3/C4 overfit after epochs 5/3; historical per-run tensor fingerprints/ctx16 cache/ISRUC raw provenance remain gaps.
- **Literature:** frozen linear EEG-FM probing is widely weak; adaptation/head design/subject calibration/privileged distillation are active but generic claims preempted; no verified peer-reviewed+code study settles EEG→BOLD native-token vs pooled readout, adaptation×paired-data regime, or shared/private BOLD variance decomposition; 2026 preprints/benchmarks (UniEFS, NVCode, NeuroSync-Bench, NEST, Band2Net, FRIST) are moving-fast novelty threats.
- **Recommendation:** Direction A refined primary; ICME 2027 target; ICML 2027 only if a generalizable quantitative regime principle is established and independently validated; D1 GO only after authorization/fidelity gates.

## Verification Evidence
- `py_compile` passed on both D0 scripts.
- `verify_d0_diagnostics.py` fresh run: `D0 verification checks: 174`, `Failures: 0`; `banded best-to-second gap max: 0.0009033399891554903`; replay diffs `normalized_mse 4.44e-16`, `pearson_r 1.67e-16`.
- Manifest JSON valid: 14 primary approved literature entries, 9 additional approved, 12 novelty-threat entries.
- Full details in `DIAGNOSIS_VERIFICATION_REPORT.md`.

## Remaining Uncertainties
- Whether the fixed 12-participant joint-64 task is learnable to materially higher skill by a properly trained supervised model (full reference absent).
- How much of the low R² is irreducible BOLD uncertainty vs readout/training/representation limitation vs preprocessing/scale; justified noise-ceiling/confound analysis not yet possible from existing artifacts alone.
- Whether native-token/nonlinear/limited/LP-FT adaptation beats matched band power/scratch under fair tuning.
- Whether harmonization/scale changes alter full-12 conclusions; whether 4→12 scalar improvement reflects sample size or confound.
- Independent-cohort (e.g., NATVIEW) availability/governance/overlap; exact supervised model priority and environment compatibility approvals.
- Literature repository runtime executability and PDF-only hyperparameter details remain unverified; novelty landscape may change rapidly.

## Current Blockers
- **GitHub push:** non-interactive HTTPS credentials unavailable (`git push --dry-run` fails with could not read Username; `git ls-remote` works and origin stays at `afd7f44...`). Local commits preserved. Authenticated command:
  ```bash
  cd /panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/t0-transfer
  git log --oneline origin/codex/t0-transfer..HEAD
  git push origin codex/t0-transfer
  ```
- **No next experiment authorized:** D1–D4 require user research-plan decision, explicit authorization, fresh fidelity/verification gates, and resource approvals. No D0 blocker in scientific data for D1 frozen/readout arms; supervised GPU arms need profiling/authorization.

## Exact Next Action
1. Human review of D0 deliverables, especially `DIAGNOSIS_PROPOSED_RESEARCH_PLAN.md` D1 recommendation and outstanding uncertainties.
2. Push local commits from an authenticated session (above command), verify remote `codex/t0-transfer` and draft PR #3; keep PR open/draft.
3. If D1 is approved: write a separate frozen D1 protocol and fresh scoped verification/authorization receipt (source-grounded official reference, fidelity gates, fair tuning, no dev/test access); implement and verify mandatory synthetic/subset-overload checks before any performance interpretation.
4. If D1 is not approved: stop the project at D0; do not automatically execute D1 or revive retired directions.

## Recovery Instructions for a Fresh Agent
- Read `AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`, `pilot/BASELINE_FIDELITY_GATE.md`, `FAST_TRACK.md`, the three installed skills under `.agents/skills/`, then this file and the `DIAGNOSIS_*` docs.
- Inspect repository state with the commands in `DIAGNOSIS_VERIFICATION_REPORT.md` §1; do not reset/force-push/discard local commits.
- Recover T1-E evidence from `.work/runs/t1-transfer/t1e-output/` (verified); D0 diagnostics can be regenerated read-only with `.work/env/neurobolt-replication/bin/python .work/t0-transfer/pilot/transfer/d0_diagnosis/t1_regularization_audit.py --root <repo> --worktree <repo>/.work/t0-transfer --outdir <repo>/.work/runs/t1-transfer/diagnosis-round2 --stages selection,prediction,features` (CPU; do not rerun T1 scientific fit). Then run `verify_d0_diagnostics.py` with the same paths.
- Do **not** repeat T1 scientific runs; do **not** access development or locked-test signal arrays; do **not** regenerate encoder features or train models without a new approved plan; do **not** modify ACM MM worktree `.work/acmmm-mm11`; do **not** revive GCPRA/T1 hypotheses or auto-resume privileged-fMRI S3; keep private data/IDs/raw predictions/credentials out of commits.
- Current verified interpreter is the lexical path `.work/env/neurobolt-replication/bin/python` (do not realpath it).

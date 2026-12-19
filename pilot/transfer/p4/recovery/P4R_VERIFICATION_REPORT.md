# P4-R — Verification Report

Status: **PASS for CPU-only independent audit and protocol proposal; STOP after
P4-R.** Base commit before P4-R artifacts:
`9006631a915f4d46324db657c6026cf27e3c17ad`. Original P4-B1 block/receipt and
P1–P3/P4-A/B0 artifacts were preserved unchanged. No GPU job, new transfer,
target/feature extraction, role assignment, fitting, outcome scoring or
locked/development NeuroBOLT access occurred.

## 1. Required protocols/skills and scope compliance

- Read/applied repository `AGENTS.md`, `pilot/SELF_AUDIT_PROTOCOL.md`,
  `pilot/BASELINE_FIDELITY_GATE.md`, `FAST_TRACK.md`, `MEMORY.md`,
  `P4A/P4B` protocol/amendment/source/statistical/verification documents and
  installed `source-driven-development`, `verification-before-completion`,
  `systematic-debugging` skills.
- P4-R scope honored: only already acquired NATVIEW files, private local
  acquisition manifest, official sources and existing verified metadata;
  CPU-only; ≤2 additional allocated CPU-core-hours; no new dataset transfers,
  GPU jobs, feature extraction, target extraction, model fitting, outcome
  scoring, participant role assignment, ACM MM access/modification or
  locked/development NeuroBOLT access.
- Isolated diagnostic path:
  `.work/runs/p4-external-validation/recovery/` (private diagnostics, official
  source copies, logs); public-safe artifacts only under
  `pilot/transfer/p4/recovery/`.

## 2. Fresh verification commands and outcomes

Executed under isolated environment `.work/env/p4-external/bin/python` with
thread limits `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
(and `CUDA_VISIBLE_DEVICES=""` for production audit):

1. `python -m py_compile pilot/transfer/p4/recovery/p4r_qualify.py pilot/transfer/p4/recovery/test_p4r_qualify.py`
   → exit 0.
2. `python -m unittest -v pilot/transfer/p4/recovery/test_p4r_qualify.py`
   → exit 0, **11 tests passed** (synthetic boundary restoration/crop,
   inconsistent boundary duration, half-sample cut geometry, missing trigger,
   duplicate trigger, invalid boundary durations including NaN/zero/negative/
   Inf/misplaced New Segment, trigger clock offset/tolerance/cluster,
   exact inclusive endpoint/bounds/preprocessing edge, fragmented blocks/
   Hamilton allocation/nested40/AR(1), channel order fixture, manifest SHA
   tamper detection).
3. `python pilot/transfer/p4/recovery/p4r_qualify.py` → exit 0, final wall
   16.77 s (internal timer ~15.4 s), user+sys CPU 16.24 s, max RSS 748,208 KB;
   final private logs `recovery/logs/p4r_qualify.log` and
   `recovery/logs/p4r_qualify.time`; final public JSON script SHA-256
   `849ef22fa72d38839f1563e80677375b79c64af1f5c34fbf772c4fd792b38fde`.
   - Independent raw file integrity: **436/436 SHA-256 matches**, **436/436
     size matches**, total **4,808,204,848 bytes**, 0 extra/missing,
     manifest SHA `bbf0b82e0d60137d88ce351d49d37db29ce70dd53679b637ca5369e6a7ec04cf`
     matches acquisition receipt.
   - `.set` chanlocs exact order/TSV match 40/40; units uV/250 Hz 40/40.
   - BOLD/motion metadata valid 40/40; boundary issues 0 actual removal
     boundaries invalid, 18 start-marker New Segment sessions; C0
     count-consistent 38/40, **not established**.
   - Original P4-B1 timing logic independently recreated: **37/40 sessions**
     (matches original receipt); corrected strict timing: **3/40 sessions /
     3/22 participants**; residual range median 1,345.5 samples, max 20,055.
   - Standard 10–20 19-channel montage: 15/40 sessions, **12/22** participants
     any single run (15/22 union-only); standard 19 + strict timing **1/22**;
     fragmented ≥120 joint **1/22**; contiguous ≥120 joint **0/22** at all
     margins. Verdict: **INFEASIBLE_UNDER_FROZEN_ELIGIBILITY**; stop required.
   - Original P4-B1 implementation/receipt untouched: `p4b_qualify.py` SHA
     `85753596f25359d765d869c07703da292ba1b35991a5f4c7b0f83e1ef7b4a625`,
     `P4B_B1_QUALIFICATION_RECEIPT.json` SHA
     `49177cc42e5f67425778639d3385c9f931ec20f845a8f6785df2bf0c45b4ad75`,
     original verdict `BLOCKED_ELIGIBILITY_GATE` preserved.
4. Public artifact validation:
   - `P4R_JOINT_ELIGIBILITY.json` parses as JSON; public-safety scan found no
     participant/session IDs (`sub-NN`/`ses-NN`), no private raw paths, no
     private manifest content; aggregate counts match private diagnostics.
   - Public eligibility flags: role_assignment_executed=false,
     target_extraction_executed=false, feature_extraction_executed=false,
     scientific_fitting_executed=false, outcome_scoring_executed=false,
     gpu_jobs_launched=0.
5. Historical artifact preservation: files under original `pilot/transfer/p4/`
   outside `recovery/` unchanged vs commit `9006631a…`; P4-B1 technical report
   and receipts preserved; no P1–P3/P4-A/B0 edits. P4-R implementation failures
   and fixes documented in `P4R_REPAIR_LEDGER.md` (P4R-R1 boolean-vs-288
   recreation flag; P4R-R2 missing summary key alias); final rerun passed.

## 3. Resource accounting (P4-R and cumulative P4)

- P4-R final production audit CPU: **16.24 CPU-s = 0.00451 CPU core-hours**;
  unit tests 0.45 CPU-s; compile ~0.09 CPU-s. Including exploratory/source
  fetches/earlier audit runs, conservative total P4-R CPU is **<0.05 CPU
  core-hours** (cap: 2 additional CPU-core-hours; cumulative P4 cap 24 h -> new
  conservative P4 cumulative ≈0.22 core-hours, remaining ≈23.78 h).
- P4-R transfer bytes: 0; new raw objects: 0; GPU hours/jobs: 0; new
  checkpoints: 0; public private-tree storage unchanged at ≈4.87 GB (recovery
  diagnostics/logs private only, small relative to 25 GB cap).
- Resource ledger progress is updated in `P4B_RESOURCE_LEDGER.json` additively
  while preserving prior B1 accounting; no new caps were requested or used.

## 4. Remaining verification limitations

- Qualification is metadata/header/event/boundary/trigger/integrity-based, not
  re-execution of EEG signal filtering or BOLD target extraction (forbidden in
  P4-R scope). Preprocessing-edge margin is derived from pinned MNE filter
  parameters (1321-sample FIR, 660-sample half-length) and resampling index
  semantics, not from a real filtered signal comparison on NATVIEW (no feature/
  target extraction authorized). Any future revised protocol must verify actual
  per-block filter/resampling edge behavior during authorized extraction.
- C0/C5 dummy-volume provenance remains unresolved from acquired files and
  official sources; sensitivity analyses cannot resolve provider preprocessing
  history without explicit provider/author metadata or a new approved design.
- P4-R did not access any external outcome, model prediction or BOLD ROI target;
  no scientific claim about external transport/falsification is made.
- Final remote/push verification is performed after committing public-safe
  artifacts; the final commit hash and remote/PR matching are reported in the
  session summary (local HEAD = remote `codex/t0-transfer` = PR #3 head ref).

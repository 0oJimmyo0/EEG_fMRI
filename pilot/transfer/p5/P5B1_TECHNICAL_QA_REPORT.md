# P5-B1 — Technical QA Report

Status: **PASS — final Stage C EEG-only extraction, Stage D prediction freeze,
Stage E target QA/scoring and read-only independent replay all passed frozen
technical contracts.** No locked-test scan/participant was substituted or
excluded; no CPU fallback, methodological/percision change or retuning occurred.
Failed pre-payload Stage C attempts were preserved and resolved without changing
frozen evaluation code/config; see [P5B1_EXECUTION_REPORT.md](P5B1_EXECUTION_REPORT.md).

## 1. Pre-access technical contract verification

- Frozen evaluation config SHA-256
  `20a6c884b87fbdcc78f96d84eb754d17021dd5f5291456a81377ac20110010b8`;
  all 7 current evaluation code hashes matched
  `P5B0Q_EVALUATION_CODE_HASHES.json`; preserved original P5-B0/P5-B0-R hashes
  unchanged. Reviewer observation 1 confirmed executable guard binds P5B0Q
  config despite residual stale textual P5B0R mentions (no code/config change).
- Accepted `run_04` provenance verified: 768/768 fit artifacts hashes/sizes
  exact (`272,956,416` B), fit manifest `ec83c7dc…667e6d`, public training
  receipt `8ffde696…da0b9b0`, private execution receipt `67d1b368…f7bb2`,
  independent PASS report `450cc92a…a4acbf7`, reference variances
  `41c7d4b3…772991`, allocations `abde39d6…faaa89`, original readiness
  `67a88193…03c57d`.
- Frozen budget-local auxiliary archive verified: 192 allocations/64 ROI,
  archive SHA-256 `14ce89d5…7f283f3`, metadata `ff14423e…bfb7f`, exact
  allocation correspondence/role-safe flags.
- Official source/checkpoint/environment verified: release metadata original
  `ae3a83c3…0b14b` (revision `dcec0d2c…7ea4`); derived authorized locked-test
  release metadata subset `782b58d0…543d0` (24 source rows copied verbatim
  from original; original unmodified; parent hash bound); official CBraMod
  revision `b9e96100…e32a`, clean models tree, checkpoint
  `0792cb80…157178`; Python 3.11.5, torch 2.12.1+computecanada/CUDA 13.2,
  NumPy 2.4.2+computecanada, SciPy 1.17.0+computecanada, pandas
  2.3.3+computecanada, MNE 1.12.1.
- Reviewer observation 2 target precision: training-role-only comparison over
  15 scans/12 participants (544,320 selected elements) confirmed publisher
  ROI columns are float32; production fresh float64 decode equals historical
  accepted float32 cache promoted to float64 with max abs diff `0.0` and 0
  differing elements, and cast back to float32 is bitwise equal for all 15.
  Exact intended cast sequence documented; no precision/method change.

## 2. Stage C final technical QA (8 locked-test scans/5 participants)

- Successful attempt 3 SLURM job `15452693` verified exactly one CUDA
  NVIDIA RTX A6000 (`torch.cuda.is_available=true`, device count 1),
  `torch.version.cuda=13.2`, `torch.autocast("cuda")` default dtype
  `torch.float16`, batch 16, official checkpoint/state
  `0792cb80…157178`/`077f9978…aefe438`, matmul TF32 false, cudnn TF32 true,
  cudnn benchmark/deterministic false; no CPU fallback.
- Stage C receipt
  `.work/runs/p5b0-confirmatory/stage_c_qualification_output_run3/qualification_receipt_private.json`
  SHA-256 `172987d4d9b4a712327814e2cb6fdd35276ce127780a433ae83e7eac4cce8c8a`;
  feature archive
  `qualified_test_eeg_features_private.npz` SHA-256
  `064db743afd33b7ea4985585c41b16bd9224e84bf17843240582ddf711ae6f27` (`33,469,982`
  B).
- Checks passed for all 8 scans / 5 participants:
  - release metadata bytes/revision and `.set`/`.fdt` source-object checksums
    verified before parser decode;
  - real EEGLAB parser exercised on locked-test `.set/.fdt` release objects;
  - exact locked 26-channel vocabulary/order digest
    `0a805ee4bbaeece87d75d63e8726e03159737b29f4b09f6014849a0bd56da66d`;
  - source sampling 250 Hz and event-preserving 250→200 Hz resampling with R149
    trigger remapping;
  - exact trigger spacing 420 ± 2 samples, 567 selected frames per scan,
    support frames 33–533 inclusive (501 common support);
  - real preprocessing/filter/centering and band-power/pretrained CBraMod
    feature extraction under historical configuration;
  - band-power `(567,520)` and pretrained CBraMod `(567,800)` finite arrays,
    complete 8-scan/5-participant coverage;
  - `eeg_only_source_read=true`, `technical_qa=true`,
    `channel_order_locked=true`, `trigger_spacing_verified=true`,
    `frame_indices_verified=true`, `support_bounds_verified=true`,
    `outcome_dependent_exclusions=false`, `no_substitution=true`;
  - `target_source_opened=false`, `target_values_decoded=false`,
    `target_archive_present=false`, `target_members=[]`.
- Attempts 1/2 failed before source payload read (original metadata non-LFS
  non-source rows / private driver path mismatch); both failure receipts and
  wrappers are preserved (`048d919e…3d7`, `cdb1cdcb…c72`); no locked-test
  payload was read until attempt 3 succeeded. Frozen evaluation code/config
  hashes were unchanged throughout; private auth/readiness were superseded to
  bind derived locked-test metadata subset with prior hashes preserved.

## 3. Stage D prediction freeze technical QA (target-free)

- Stage D receipt/wrapper at private
  `stage_d_prediction_output/prediction_manifest_private.json` SHA-256
  `1f6d48f838bbc2ef8229c273a38d46015f91c0b80e1fc0368b3a029eddbbaacf`
  (`493,130` B), status
  `FROZEN_PREDICTIONS_ARCHIVED_BEFORE_ANY_TARGET_ACCESS`; target flags all
  false; target checksum not accessed.
- Exact 768 prediction files (`predictions/*.npz`) coverage; total bytes
  `1,578,146,304`; families 384/384; budgets 384/384; arms 384/384; each file
  exact keys `scan_ids` + 8 `pred|<scan>` arrays, shape `(501,64)`, dtype
  `float64`, finite; all prediction and accepted artifact hashes/sizes exact.
- Independent memory-bounded pre-E verifier (no targets; verifier SHA-256
  `ed405a97…a1f7a6`) recomputed all 6,144 scan prediction arrays from frozen
  scalers/coefficients/intercepts: max abs/rel diff `0.0`/`0.0`, 0 nonzero
  arrays within pre-frozen `1e-12`; report status
  `INDEPENDENT_PREDICTION_VERIFICATION_PASS` (private receipt SHA-256
  `2949278b…4191a`). Prediction manifest SHA-256 was bound into private
  authorization/readiness (`d36fb2e2…56ca4` / `f5423c74…8f65`) before Stage E;
  public freeze receipt [P5B1_PREDICTION_FREEZE_RECEIPT.json](P5B1_PREDICTION_FREEZE_RECEIPT.json)
  SHA-256 `9edf1135…a51202`.

## 4. Stage E target QA and one-shot technical contract

- Stage E executed **exactly once**; state path absent before run and consumed
  exclusively to `SCORING_COMPLETE`; no state reset/re-run/second scoring
  summary/alternate output directory. Private summary SHA-256
  `c69fb939512aa2c3ebdf6ee6891e2fb501f0fabdb4a28bea907185fce527447a`
  (`191,233` B).
- Execution trace ordering verified: prediction freeze complete before
  one-shot state consumed before target loader invoked; per-scan source
  checksum verification before value decode; target decode/QA complete.
  Flags all true as required; `target_archive_created=false`.
- Target QA passed on all 8 locked-test scans / 5 participants: release
  metadata subset/checksum verified; target `.pkl` source SHA-256 verified
  before decode; DataFrame exactly two global columns + 64 unique ordered ROI
  columns with canonical digest
  `4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443`;
  source row count/trigger alignment/frame selection/support/finite target
  checks passed; complete coverage, no substitutions/exclusions; selected
  targets kept in memory only (no target archive).
- Common-reference accepted variances `41c7d4b3…772991` and frozen budget-local
  archive `14ce89d5…7f283f3` verified/consumed unchanged; primary/supporting/
  secondary metric definitions and classification thresholds unchanged.

## 5. Independent final verification technical QA

- Separate read-only verifier (SHA-256
  `c89402dc7dbe232064e82aa3e414b76da98cfd24b2599edea0bcef25296856d7`)
  did not call Stage E or create second scoring state/summary. It independently
  checksum-verified/decoded target sources, verified prediction manifest/file
  coverage (768 files, `1,578,146,304` B), 6,144 scan metric arrays, all
  participant/ROI/universe/draw aggregations, interactions, exact 32-pattern
  sign-flip, bootstrap (seed 20261221, 10000, 126 multisets), descriptives,
  rankings/reversals, achieved alpha/df and classification; compared all
  reported fields within pre-outcome-frozen `1e-12` tolerance with exact
  counts/labels resulting in **0 errors**, status
  `INDEPENDENT_FINAL_VERIFICATION_PASS` (private receipt SHA-256
  `f0bff40f…013e6d`). No material discrepancy found; no post-exposure repair
  or rerun occurred.

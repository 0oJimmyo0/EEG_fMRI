# P6-D — Scope Reconciliation and Feasibility Blocker Report

Status: **BLOCKED before real-data execution — decision `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`.** Created `2026-12-20T22:55:59Z`.

## Discrepancy between the original mechanistic plan and the latest reduced proposal

The original prospective P6-D plan (`P6B0_MECHANISTIC_ANALYSIS_PLAN.md`) and its binding amendment A2 (`P6B0A_MECHANISTIC_ANALYSIS_PLAN.md`, `P6B0A_FROZEN_CONFIG.json`, `P6B0A_RESOURCE_LEDGER.json`) specified a mechanistic and sensitivity programme with three components:

1. prespecified representation-geometry, rank/spectrum, covariance/subspace, autocorrelation/ESS, alpha/df/boundary, universe/draw and MSE-decomposition diagnostics on verified P6-B1/P6-C artifacts;
2. exactly **1,344 controlled normalization outer fits**: 1,152 non-deployable `transductive_full501` fixed-alpha refits (six primary representations × B1440/B720 × N3/N9 × 4 outer folds × 12 draws) plus 192 qualified non-primary `UBM_fullrecord_vs_training_scaler` refits, with the infeasible 64-frame calibration intervention removed entirely and no 52-frame substitute;
3. descriptive scientific synthesis linking observed allocation interactions to geometry, shift, redundancy, readout complexity and normalization, with no confirmatory/causal/external claim.

The latest `P6C_P6D_SCOPE_PROPOSAL.md` reduced P6-D to analysis-only synthesis and a method-note option (D1/D2), omitted Task 1 diagnostics and Task 2 interventions entirely, and proposed no new fits or UBM sensitivity. It therefore did not address the frozen mechanistic questions. The researcher explicitly rejected that reduction and restored the original amended P6-D scope, including the 1,152 + 192 = 1,344 outer-fit intervention matrix. This recovery is recorded in `P6D_FROZEN_CONFIG.json`.

## Feasibility verification before real-data execution

Both the prompt and AGENTS require feasibility verification before real-data execution and stopping if the recovered frozen methodology requires substantive changes, unresolved implementation contracts or increased resources. We performed only synthetic profiling/audits (zero real EEG/target access for P6-D execution; no pre-access freeze created) and found three blockers:

### Blocker 1 — literal per-allocation UBM alternative extraction exceeds the 1 GPU-hour cap

- P6-D allocation subset: 192 allocations = 4 universes × 12 draws × 2 budgets (B1440/B720) × 2 participant counts (N3/N9).
- Literal UBM alternative protocol: for each fold/allocation, compute per-channel median/IQR only from the exact allocated outer-training EEG segments, apply to training and outer-held scans, then run official UBM encoder. Each allocation requires UBM features for its outer-training allocated frames and all outer-held scans.
- Frames required across 192 allocations: outer-training allocated frames `207,360`; outer-held evaluation frames `360,720` (held scans per universe 4/4/4/3 × 501); total **`568,080` support frames = `1,136,160` 8-s half-window encodes**.
- Official-source synthetic A6000 benchmark (frozen P6-B1 UBM `batch_frames=8`, official bf16 varlen attention; no real data): `3.678 s` per 501 frames (`136.22 frames/s`); batch 32–256 range `3.50–3.69 s` (`135.8–143.1 frames/s`), so batch tuning cannot remove the bottleneck and would alter frozen batch/precision condition. Model load ~28–30 s/job.
- Forward-only time at best observed throughput: `568,080 / 143.05 = 3,971 s = 66.2 min = 1.103 GPU-hours`; at frozen batch 8: `4,170 s = 69.5 min = 1.158 GPU-hours`. This excludes model load, official preprocessing, per-allocation scaler estimation, window construction, I/O and any verification/smoke. Two synthetic profile jobs already consumed `103 s = 0.0286 GPU-hours`, leaving `0.9714 h` under the 1 GPU-hour cap. **The literal intervention cannot be executed within the authorized A6000 GPU cap.**
- Literal per-allocation features needed for independent replay: `568,080 × 1536 × 4 = 3,490,283,520 B`, about 75× the frozen planning line item of `46,172,160 B` (single 15-scan cache). The planning resource ledger is internally inconsistent with the literal per-allocation scaler protocol, even though total private storage would remain under 10 GB.

### Blocker 2 — unresolved transductive_full501 aggregation contract

The frozen plan says to fit per-feature mean/scale using all 501 support frames of the evaluation scan and apply it to training/evaluation features, refit outer Ridge at frozen Arm A selected alpha for that allocation, and count 1,152 outer fits plus 288 aggregate prediction conditions. However, outer folds hold 3 participants with **4/4/4/3 scans** in this cohort. Literal per-evaluation-scan normalization implies 1,152 allocations × held scans = **4,320 distinct outer refits/models** (larger artifacts/predictions), conflicting with the frozen 1,152-fit count. A single model per allocation requires pooling/aggregating all outer-held evaluation scans’ 501-frame features (or another rule) not specified in the frozen text. No silent choice is permitted; explicit resolution is required.

### Blocker 3 — ambiguous UBM allocated-segment sample definition

“Exact allocated outer-training EEG segments after official filtering/scaling base” does not state whether per-channel median/IQR is fit over (i) all half-window samples for allocated frames with overlap duplication, (ii) the deduplicated contiguous raw sample union covered by allocated frames’ half-windows, or (iii) raw support frame spans. These yield distinct scalers/features. Exact definition must be frozen before execution.

## What was verified successfully (synthetic only)

- Official UBM `Processor`/`EegExtractor` source path was inspected: notch `[50,60]` → FIR band-pass `0.1–75 Hz` → resample 200 Hz → full-record per-channel `sklearn.RobustScaler` → window extraction → clamp `±20` → float32 at Processor boundary; official encoder uses two contiguous 8-s halves and MNI305 positions.
- Synthetic official-Processor audit matched an independent full-record filtered/resampled + official `RobustScaler` + clip ±20 implementation to max abs diff `4.77e-7` (relative `1.46e-7`), confirming the insertion point for a training-only alternative scaler.
- Official pinned UBM source revision, checkpoint/config hashes and loaded-state fingerprint were read from verified P6-A1/P6-B1 public/private bindings; no download or shared-environment edit occurred.

## Required researcher decision (stop condition)

P6-D execution is stopped before any real-data access or pre-access freeze. To proceed, the researcher must explicitly choose one of:

- **A:** authorize increased A6000 GPU cap (`≥2 GPU-hours` recommended to cover literal 192-allocation extraction, smoke, and verification) and confirm per-allocation UBM feature storage (~3.49 GB, still within the 10 GB storage cap), while retaining the literal frozen methodology;
- **B:** explicitly authorize a versioned methodology clarification/reduction for the UBM sensitivity (e.g., fold-level/global training-only alternative scaler or deferral) and refresh the resource ledger; or
- **C:** authorize P6-D Task 1 diagnostics and a clarified transductive intervention only, deferring UBM sensitivity;
- for all options, explicitly resolve the transductive multi-scan pooling contract and the UBM allocated-segment sample definition.

No P6-D scientific results, geometry results, intervention results, independent replay or scientific decision exist because the feasibility gate failed before real-data execution. **STOP after Task-0 feasibility blocker; P7 remains unauthorized.**

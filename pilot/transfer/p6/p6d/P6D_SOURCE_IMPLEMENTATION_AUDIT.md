# P6-D — Task-0 Source and Implementation Audit (Scope Recovery and Feasibility)

Status: **BLOCKED before real-data execution — `P6D_BLOCKED_FEASIBILITY_BEFORE_REAL_DATA_EXECUTION`.** Created `2026-12-20T22:55:59Z`. No P6-D pre-access freeze, real-data extraction, target decoding, intervention fitting, scoring or scientific result was executed. P6-B1/P6-C and historical artifacts were read-only; no file in `pilot/transfer/p6/p6b1/`, `pilot/transfer/p6/p6c/` or earlier stages was modified.

## 1. Authoritative recovered scope

The latest `P6C_P6D_SCOPE_PROPOSAL.md` proposed only analysis-only synthesis/documentation options (D1/D2) and explicitly deferred all controlled interventions; that proposal does not address the mechanistic questions frozen in P6-B0/P6-B0-A and was rejected as insufficient by the researcher. The recovered scope is the original amended P6-D plan in `P6B0A_MECHANISTIC_ANALYSIS_PLAN.md` (amendment A2; preserved in `P6B0A_FROZEN_CONFIG.json` and `P6B0A_RESOURCE_LEDGER.json`):

- **Task 1:** prespecified representation-geometry and readout diagnostics on verified existing caches/artifacts (MSE decompositions `B²+A²+U` primary and `B²+S²+R` diagnostic with exact common-reference closure; covariance spectrum/effective rank/PR/entropy erank/condition/rank90-95-99; standardization sensitivity; cross-participant covariance and canonical subspace similarity; prediction/target covariance similarity; selected alpha/achieved df/boundary/near-tie diagnostics; temporal autocorrelation/ESS; training-universe/draw sensitivity; prediction variance and correlation-versus-NMSE disagreement), comparing conventional, pretrained and available architecture-matched random representations.
- **Task 2:** frozen normalization interventions exactly **1,152 `transductive_full501` non-deployable fixed-α outer refits + 192 qualified `UBM_fullrecord_vs_training_scaler` outer refits = 1,344 outer fits**. `calib64_disjoint` is removed entirely and **no 52-frame substitute** is permitted. Synthetic verification, representative real-data smoke qualification and independent complete-matrix replay are mandatory.
- **Task 3:** descriptive synthesis addressing geometry/shift/redundancy/readout/normalization associations without confirmatory/FWER/causal/external/post-hoc-rescue claims.

## 2. Official UBM normalization implementation audit (source-based, synthetic only)

Official source is pinned from P6-A1 (`universal-brain` rev `8bb91c7dfe6336eb3839436aee4568d4b9bad0ed`; official files `universal_brain/processor.py` and `universal_brain/checkpoints.py`; wrapped model loaded-state fingerprint `d61dcf17…`; official checkpoint/config hashes unchanged from P6-A1). Inspected official `Processor`/`EegExtractor` path and installed `neuralset` extractor source:

1. `Processor.__call__` saves the input MNE raw to a temporary FIF and constructs an official `Eeg` event; `Processor.from_tokenizer` uses the checkpoint tokenizer extractor configuration with `infra.keep_in_ram=True`.
2. `MneRaw._preprocess_raw` executes, in order: channel picks → notch filter `[50,60]` expanded to harmonics `[50,60,100,120]` (MNE zero-phase FIR notch) → FIR band-pass `(0.1,75.0)` Hz → resample to `200 Hz` → per-channel `sklearn.preprocessing.RobustScaler()` fit and transform over the **full resampled recording** → finite check → timed-array extraction → clamp `±20.0` on each requested window → `float()` casting to float32 at the Processor boundary. Official `store_dtype` is set to `float16` in config; in the in-memory `Processor` path, synthetic windows matched manual full-record RobustScaler+clamp within `4.77e-7` max abs (`1.46e-7` relative), so no additional hidden normalization step was observed in the in-memory path.
3. The official encoder consumes two contiguous non-overlapping 8-s halves (`1600` samples at 200 Hz) per support frame (`half0=[t−16 s,t−8 s)`, `half1=[t−8 s,t)`), produces `(B,304,768)` tokens per half, and pools half token means into ordered 1536-d and global 768-d features; MNI305 positions come from official `ChannelPositions`/montage and matched direct montage lookup in P6-A1 (`7.45e-9`).
4. Official UBM precision contract (P6-A1 v4) pins float32 weights/activations with official `neuraltrain 0.5.0` Ampere `cc≥8` varlen attention internally casting q/k/v to bfloat16; P6-B1 extraction used `batch_frames=8`. Larger batches do not improve throughput materially and would alter frozen batch/precision conditions.

Synthetic official-source audit (no real EEG): synthetic 19-channel 120-s 250-Hz data passed through the official `Processor` yielded windows matching an independent manual extraction of the official filtered/resampled full-recording base + official `sklearn.RobustScaler` fit on the full recording + clip ±20 to max abs diff `4.77e-7`. This validates the insertion point for a training-only alternative scaler (scale filtered/resampled full recording using an allocation-only median/IQR, clip ±20, then feed the official encoder), but does not resolve the feasibility/contract blockers below.

## 3. Synthetic official UBM encoder throughput audit (no real data)

Synthetic official UBM encoder benchmarks on one allocated NVIDIA RTX A6000 (official P6-A1 environment, pinned source/checkpoint, float32 weights, official bf16 varlen attention) measured on 501 frames (1,002 half-windows) with model load separately:

| Batch frames | Seconds for 501 frames | Frames/s |
|---:|---:|---:|
| 8 (frozen P6-B1 contract) | 3.6780 | 136.22 |
| 32 | 3.5022 | 143.05 |
| 64 | 3.6894 | 135.79 |
| 128 | 3.5695 | 140.36 |
| 256 | 3.5808 | 139.91 |

Model load took 28.0–30.3 s per GPU job. Peak allocated GPU memory ranged up to ~6.05 GB at batch 256 and ~0.58 GB at batch 8.

## 4. Implementation contract issues found before real-data execution

- **Transductive_full501 multi-scan aggregation is unspecified.** The frozen plan says to fit per-feature mean/scale using all 501 support frames of the evaluation scan and apply it to training/evaluation features, but outer folds hold 4/4/4/3 scans across 3 held participants; a per-evaluation-scan scaler implies 1,152 allocations × held scans = **4,320** distinct refits/models, not the frozen **1,152** outer fits and 288 aggregate prediction conditions. A single model per allocation requires an unspecified aggregation of multiple outer-held scans (e.g., pooled 501-frame rows). This must be resolved explicitly rather than silently chosen.
- **UBM alternative-scaler allocated-segment definition is ambiguous.** “exact allocated outer-training EEG segments after official filtering/scaling base” could mean the concatenation of all half-window samples for allocated frames (with overlapping sample duplication), the deduplicated union of contiguous sample spans covered by allocated frames’ half-windows, or the raw support segment spans. These yield different per-channel median/IQR statistics and therefore different UBM features.
- **UBM alternative feature storage/replay contract conflicts with planning ledger.** The frozen resource line item budgets `46,172,160 B` (a single 15-scan 1536-d cache), but literal per-allocation scalers require 192 distinct feature representations for training and outer-held frames (`568,080` support frames ×1536×4 = `3,490,283,520 B`) for independent replay without additional GPU extraction.
- **No substantive methodology change was made.** These issues are reported for explicit researcher decision as required by the prompt.

## 5. Verification requirements frozen for any future authorized execution

Any future P6-D execution must include: fresh config/pre-access freeze binding source/config/code/feature/target/model/precision/role/resource requirements; synthetic fixtures for exact MSE decomposition identities and common-reference closure, reference-variance invariance, ESS/autocorrelation (including constant/negative/taper/alternate K), zero-variance/rank-deficient covariance/subspace fixtures, transductive scaler/Ridge parity with independent sklearn `StandardScaler+Ridge(solver="svd",fit_intercept=True)` and target-access audit; official UBM normalization and training-only alternative verification; representative real-data smoke qualification; independent complete-matrix replay of all 1,344 fits, scoring and analyses; fresh tests; public-safe closeout. P6-D stopped before any of these real-data gates.

# P5-B0-Q — Pre-Execution Freeze (Selection, Historical Inference, Tolerances, Criteria)

Status: **FROZEN BEFORE ANY FRESH EEG FEATURE EXTRACTION OR REAL TARGET
DECODE/VERIFICATION (2026-12-19 local session)**. Machine-readable authority:
[P5B0Q_CONFIG.json](P5B0Q_CONFIG.json). Historical audit:
[P5B0Q_HISTORICAL_FEATURE_AUDIT.md](P5B0Q_HISTORICAL_FEATURE_AUDIT.md).
Starting commit: `e52686d8b0469f519d9de9591957ea0d7d777f35`.

This document freezes the deterministic 3-training-scan metadata-only selection
(already materialized as a private selection record before extraction), the
exact historical CUDA-autocast inference configuration, numerical tolerances
and qualification/stop criteria, and resource caps. It must not be edited after
fresh extraction begins; any later failure is reported without loosening
tolerances or substituting CPU.

## 1. Scope and isolation

- Only existing discovery **training-role** source files are allowed: sealed P0
  role manifest SHA-256
  `dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`
  (12 participants / 15 scans), release
  `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`, official NeuroBOLT code
  `b51b966516a9b0c0a87e6ee6a7b997101a443394`.
- Locked-test and development signals/features/targets/predictions/outcomes/
  private test manifests remain strictly prohibited and unopened. No
  scientific outcome scoring, new hypotheses, training refits, external data
  acquisition, new checkpoints, neural training or ACM MM modification.
- No production P5-B1 authorization, readiness or locked-test allowlist may be
  created. No production `PredictionFreezeToken` may be issued in P5-B0-Q.
- Fresh extraction is bounded to at most **3 existing training scans**, one
  scheduler-compliant isolated single-A6000 GPU job with walltime limit
  `00:10:00` and 1 requested CPU (allocated GPU-hours ≤ `0.25`; requested-job
  upper bound `0.1667` GPU-hours), additional allocated CPU-core-hours ≤ `2.0`,
  private storage ≤ `5,000,000,000` bytes, zero new transfer/checkpoints/training.

## 2. Frozen deterministic metadata-only scan selection

Private selection record (owner-only, outside Git):
`.work/runs/p5b0-confirmatory/p5b0q/training_scan_selection_private.json`,
SHA-256
`35fb66f98397bf936cb14be0bdb9d46d5315082d1f5dfaaaf6623487db3171f2`.
Training-only filtered release metadata:
`.work/runs/p5b0-confirmatory/p5b0q/release_metadata_training_only_private.json`,
SHA-256
`42a61519bcc9e816bf7bde0108d5f58bb01b2945b2aaac72f7d4ab4282ff7590`
(contains source-checksum LFS metadata for only the 3 selected training scans;
no locked-test/development entries). Public config binds both hashes; public
files contain no real scan/participant identifiers (only anonymized index
hashes in private receipts and aggregate counts here).

Frozen rule (uses only metadata; no feature values or targets):

1. Read the sealed P0 training scan list (15 scans / 12 participants).
2. Read each training scan's EEGLAB header `n_times` via MNE metadata-only
   header (no array decode needed for selection) and context
   `trigger_samples` first/last metadata.
3. Sort distinct `n_times` values ascending, take the first up to 3 target
   lengths.
4. Iterate 3-combinations of sorted training scan IDs in lexicographic order;
   select the first combination with 3 distinct participants whose `n_times`
   set covers all target lengths. If infeasible, fallback lexicographic first
   3 distinct participants (not used).
5. Freeze lightweight filtered training-only release metadata for the selected
   3 scans (from sealed P0 source checksums; do not open other role metadata).

Frozen metadata-only selection outcome (aggregates only):

- selected scans: **3**; distinct participants: **3**;
- available distinct recording lengths across 15 training scans: **2**
  (`301874`, `301875` samples at 250 Hz); selected distinct recording lengths:
  **2** (`301874`, `301875`), i.e., selected covers both recording lengths;
- first trigger sample is identical `3360` for every training scan (no trigger
  offset variation is available among training scans); selected last trigger
  samples cover both values `241079` and `241080`, corresponding to the two
  recording lengths;
- all 15 training scans have 250 Hz sampling and 32/36 raw EEG channels; the
  production-locked 26-channel vocabulary/order is applied after parsing.

Anonymized private index hashes of the three selected scans (prefixes):
`6de89c2d0ec6`, `f19c6e30496a`, `90452816af9b`.

## 3. Frozen historical inference configuration

Fresh CBraMod features MUST reproduce the historical P0/P3 training-cache
configuration documented in `P5B0Q_HISTORICAL_FEATURE_AUDIT.md`:

- Python 3.11.5; torch module 2.12.1 / distribution `2.12.1+computecanada`
  with CUDA runtime `13.2`; NumPy `2.4.2+computecanada`; SciPy
  `1.17.0+computecanada`; pandas `2.3.3+computecanada`; scikit-learn
  `1.8.0+computecanada`; MNE 1.12.1 (module/distribution versions recorded).
- Official CBraMod revision
  `b9e961003214326972c567eff390e75b0287e32a`, clean `models` tree, official
  checkpoint SHA-256
  `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`;
  strict `weights_only=True` load, `proj_out = torch.nn.Identity()`,
  `.cuda().eval().requires_grad_(False)`; state SHA-256 must equal
  `077f9978a7d372ca912221925a84956eacbdea6c9336af5fa6f250901aefe438`.
- Exactly one CUDA device whose name contains `A6000` (`NVIDIA RTX A6000`);
  no CPU fallback.
- Historical seed lines `torch.manual_seed(12345)` and
  `torch.cuda.manual_seed_all(12345)` before extraction loop; no deterministic
  algorithm override (match historical defaults).
- Centered waveform shape `(b,26,3200)` float32, batches of contiguous 16
  frames; reshaped to `(b,26,16,200)`, `torch.from_numpy(...).cuda() / 100.0`
  (float32 CUDA division once); inference context
  `torch.inference_mode(), torch.autocast("cuda")` with default CUDA dtype
  **float16**; token shape check `(b,26,16,200)`; pooling
  `tokens.float().mean(1).reshape(b,4,4,200).mean(2).flatten(1)` to CPU NumPy
  float32, concatenated as float32 `(567,800)`.
- Band power from current production primitives is CPU NumPy/SciPy using the
  same historical Stage-D environment versions (full-scan 0.5-Hz MNE FIR
  high-pass, inclusive 3201-sample centered epochs, four 4-s blocks, Welch
  `nperseg=400`, five bands, `log(max(sum,1e-12))`, raw `(567,26,4,5)` float32
  then `[time_block,channel,band]` flatten 520); no GPU inference is involved
  in band power.
- The isolated GPU job must record actual runtime package versions, device
  name, CUDA/autocast dtype/default, TF32 backend defaults, per-encoder state
  fingerprint before/after extraction, batch size, elapsed wall/CPU, and
  scheduler allocation receipt. If any required historical setting cannot be
  reproduced, the job stops and P5-B0-Q reports NO-GO; it must not silently use
  CPU or alternate dtype/device settings.

## 4. Frozen numerical tolerances and pass/fail criteria

All criteria were fixed from historical predeclared tolerances/numerical
precision and accepted P5-B0 verification tolerances before fresh extraction; no
criterion may be loosened based on observed differences. Exact metadata
comparisons require exact equality. All arrays must be finite.

### 4.1 Feature parity (3 scans, all 567 frames and 501 support frames)

Required exact: release metadata/source checksums verified (`.set`, `.fdt`
before decode), real EEGLAB parser execution, source sampling 250 Hz, R149
event-preserving 250→200 Hz resampling, trigger spacing 420±2, selected frame
indices `(567,)` contiguous, selected triggers, support `33..533` (501),
locked 26-channel order/digest, shapes `band_power (567,520)` and
`pretrained_cbramod (567,800)`, historical cache raw dtypes both `float32`,
all finite, and exact agreement for discrete metadata/frame/trigger/channel
ordering.

| Family | Elementwise allclose | Max abs diff | Relative RMSE | Cosine min | Standardized RMSE max | Per-dimension |
|---|---|---|---|---|---|---|
| band_power | `atol=2e-5`, `rtol=0` | `2e-5` | `2e-4` | `0.999999` | `2e-4` | all 520 dims finite and elementwise within tolerance; report max/mean abs, RMSE, rel RMSE, cosine, standardized |
| pretrained_cbramod | `atol=2e-5`, `rtol=2e-4` | `2e-5` | `2e-4` | `0.999999` | `2e-4` | all 800 dims finite and elementwise within tolerance; report same metrics |

Definitions:

- Relative RMSE = `||fresh - historical||_2 / max(||historical||_2, 1e-12)`
  over the family array (all 567 frames; support-slice metrics also reported).
- Cosine = flattened vector cosine `dot(fresh, historical) /
  (||fresh||*||historical||)` (all elements; also per-dimension).
- Training-standardized discrepancy = `(fresh - historical) / sd_historical`,
  where each family's per-dimension mean/SD (`ddof=0`) are computed from
  accepted historical training caches over all **15 training scans × 501
  support frames** (`8505` rows; support `33..533`); zero/near-zero SD is
  rejected. Report standardized max abs, mean abs and RMSE; pass criterion is
  standardized RMSE ≤ `2e-4` for each family (cosine/standardized diagnostics
  supplement, never replace, elementwise/max-abs/RMSE criteria).
- Tolerances derive from historical Stage-D spectral replay
  `atol=2e-5, rtol=0` and historical official-CBraMod replay
  `atol=2e-5, rtol=2e-4` (which achieved zero error under this exact
  CUDA-autocast environment); relative RMSE/cosine/standardized bounds provide
  single-precision/fp16 numerical-precision safeguards independent of observed
  fresh differences.
- Additional required comparisons against historical reference extraction:
  real parser/intermediate checks against historical `pilot/extract.py` and
  `pilot/stage_d/tokens.py` path on the selected training scans (raw channel/
  units/sampling/triggers/frames/filtered centered waves/band-power paths) and
  fresh feature checks on both all-567-frame and support-501 slices.

### 4.2 Frozen prediction parity (all 768 accepted run_04 configurations)

Scope: all `768` accepted fit artifacts (192 allocations × 2 families × 2
arms; both budgets `720/1440`; all four universes/draws), using accepted
`run_04` artifacts resolved via verified provenance; compare predictions from
historical accepted features versus fresh P5-B0-Q features on the **3 selected
training-role scans**, over all 567 frames and support 501 frames; **numerical
parity only**, no target access/scoring/accuracy/NMSE interaction/scientific
comparison and no refit/modification of frozen artifacts.

Formula identical to accepted Stage D (`float64`):
`pred = ((x - feature_mean) / feature_scale) @ coef + intercept`.

Pass criteria (derived from accepted P5-B0 predeclared tolerances
`prediction_max_abs=1e-5`, `prediction_max_rel=1e-5`):

- max absolute prediction difference ≤ `1e-5` for every artifact/frame set;
- max relative elementwise difference
  `max(|fresh_pred - historical_pred| / max(1, |historical_pred|)) ≤ 1e-5`;
- concatenated relative RMSE
  `||fresh_pred - historical_pred||_2 / max(||historical_pred||_2, 1e-12) ≤ 1e-5`
  reported for every artifact/frame set;
- RMSE reported for every artifact/frame set;
- tolerance failures allowed: **0** across all 768 artifacts/both families/both
  budgets/both arms.

### 4.3 Frozen target-parser and budget-local reference criteria

Target parser/QA on training-role targets only (all 15 training-role release
targets; selected 3 additionally documented in parser report):

- Training-only filtered release metadata bytes hash verified; target source
  `.pkl` SHA-256 verified against bound LFS metadata **before** opening/decoding
  pickle;
- pickle decodes to `DataFrame`; exactly two global columns
  `global signal clean`, `global signal raw` + 64 unique ordered ROI columns
  with canonical JSON digest `4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443`;
  row count equals Stage C/context `source_trigger_count`; selected rows at
  Stage C frames indices form `(567,64)` finite targets; frames/triggers/support
  checks exact;
- numerical agreement with historical accepted targets (accepted context
  `bold` float32): production decoded float64 targets cast to float32 must be
  **bitwise equal** to historical accepted float32 targets for all 15 scans;
  direct float64-vs-float32 max abs difference reported; tolerance failures 0;
- training-only qualification uses shared post-checksum target decode/QA helper
  through an explicit training-only role/config path; production target loader
  still requires valid `PredictionFreezeToken` and remains fail-closed before
  token. No production token is issued/created.

Budget-local auxiliary reference archive (secondary denominator only; never
used for fitting, selection or primary common-reference endpoint):

- Compute all **192** canonical allocations from accepted
  `run_04/allocations_private.json` (SHA-256 `abde39d6…f7dfaaa89`) + verified
  training-role targets: for each allocation, concatenate target rows at
  `support[segment_start:segment_end]` for each entry in accepted allocation
  order; verify `sum(length) == allocation.budget`; compute per-ROI population
  mean and variance (`ddof=0`, shape 64) over concatenated allocated fit-segment
  rows; support `33..533` inclusive.
- Coverage/dimensions/finites rules: exactly 192 dataset IDs in deterministic
  sorted order matching accepted allocation keys; mean/variance shape `(192,64)`;
  all values finite; all variances `> 1e-12`; exact allocation correspondence
  (dataset_id, order, budgets, segment bounds, lengths verified).
- Independent reconstruction must agree within `max_abs <= 1e-10` and
  `max_rel <= 1e-10` for both means and variances (matching accepted P5-B0
  reference-variance tolerance `1e-10`/`1e-10`; mean uses same numerical
  precision bound).
- Store private immutable archive (owner-only, read-only mode `0400`) at
  `.work/runs/p5b0-confirmatory/p5b0q/budget_local_reference_archive_private.npz`
  (`schema p5b0q-budget-local-reference-archive-v1`, arrays `dataset_ids`,
  `mean`, `variance`; metadata JSON bound by SHA-256) and bind both SHA-256
  values/bytes into the superseding evaluation config. Future production Stage E
  uses verified frozen archive mode and never reconstructs from training caches
  after target exposure.

## 5. Frozen post-qualification update rule and stop conditions

- If and only if all feature, prediction, target-parser and budget-local
  reference criteria pass with zero failures, update production evaluation
  loader/config to historical CUDA-autocast inference and frozen budget-local
  archive while preserving original CPU implementation (`encode_cbramod_features`
  legacy path), historical configs/receipts and accepted `run_04` artifacts
  byte-identical.
- Re-run complete synthetic C/D/E and adversarial isolation test suite after
  code/config changes; verify all 768 accepted artifacts byte-identical before
  and after; record superseding config/code hashes in a new ledger without
  altering original P5-B0/P5-B0-R config/code hash records.
- If any criterion fails or the historical CUDA-autocast configuration cannot
  be reproduced without CPU substitution/tolerance loosening, stop, preserve
  exact failure receipts, report NO-GO for separate P5-B1 authorization, and do
  not silently retry with a different configuration, scan set, budget or
  methodology.

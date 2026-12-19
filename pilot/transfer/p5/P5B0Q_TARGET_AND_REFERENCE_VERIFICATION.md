# P5-B0-Q — Training-Only Target Parser and Budget-Local Reference Verification

Status: **PASS — real release-direct target parser/QA verified on all 15
training-role targets and all 192 allocation budget-local reference
means/variances independently reconstructed/frozen.** No locked-test/development
target or metadata access occurred, no production `PredictionFreezeToken` was
created, and the archive is auxiliary secondary-denominator material only
(never used for fitting, model selection, or primary common-reference endpoint).
Machine-readable aggregate receipt:
[P5B0Q_VERIFICATION_RECEIPT.json](P5B0Q_VERIFICATION_RECEIPT.json).

## 1. Real release-direct target parser/QA (training role only)

The training-only qualification path used the shared production target
decode/QA primitive `p5b1_production_loader.decode_verified_target_source` with
the bound training-only filtered release metadata (SHA-256
`9adac3fa04bc14e3005e3f4eb7945ace6e0cd728028ef55eabe962e31fdd781c`) and sealed
P0 training role manifest (SHA-256
`dc542c4fd490ddb9304e3060a8611cabe709d2770369dbe9fcfdd4e1dc9bc120`).
The path never calls `issue_prediction_freeze_token`; production
`load_and_decode_targets` continues to require a valid
`PredictionFreezeToken` and fails closed otherwise.

Verified on **all 15 existing training-role release-direct target pickles**
(selected 3 scans additionally exercised with production EEG parser timing;
historical timing comparison exact):

| Check | Result |
|---|---|
| Target source-object `.pkl` SHA-256 verified against bound release metadata **before** opening/decoding pickle | PASS, 15/15 |
| Trace order `read_started → checksum_verified → decode_started → decode_completed` per scan | PASS, exact 15/15 |
| Pickle decodes to pandas DataFrame | PASS, 15/15 |
| Exactly two global columns `global signal clean` / `global signal raw` + 64 unique ordered ROI columns | PASS, 15/15 |
| Ordered DiFuMo-64 ROI identity digest `4dfb892b76d3564ae72f39788dfc2d59d0952a3336ffc0089c94cd51664ea443` | PASS, 15/15 |
| Row count equals historical `source_trigger_count` (575 each) and Stage C timing count | PASS, 15/15 |
| Stage C frame indices select contiguous rows `(567,)` bounds-valid; selected shape `(567,64)` | PASS, 15/15 |
| Selected targets all finite; trigger order/spacing 420±2; support 33–533 valid | PASS, 15/15 |
| Selected 3 scans: production EEG parser timing equals historical context timing and target decode timing | PASS, exact |
| Production decoded float64 cast to float32 is **bitwise equal** to historical accepted context float32 target (`bold`) | PASS, 15/15 |
| Direct production decoded float64 vs historical float32 max abs difference | `0.0` across all 15 scans |
| Production `PredictionFreezeToken` created/issued | `false` |
| Raw training target arrays persisted to disk by qualification | No (in-memory only; no target archive written) |

This verifies release-direct target parsing against historical accepted targets
without creating a production locked-test prediction token or weakening target
isolation; no real locked-test/development target pickle was resolved, hashed
or opened.

## 2. Budget-local auxiliary reference archive (192 allocations)

Using the verified accepted `run_04/allocations_private.json` (SHA-256
`abde39d6f78d2b73fbb3a46c952b8246de13709d5c98bb555caf0a7fbdfaaa89`) and the
verified training-role targets:

- Computed all **192** canonical allocation budget-local reference means and
  variances from allocated fit segments in support coordinates 33–533:
  for each allocation, concatenate target rows `support[segment_start:segment_end]`
  for each accepted entry in allocation order, verify
  `sum(length) == allocation.budget`, and compute per-ROI population mean and
  variance (`ddof=0`, 64 dimensions) over concatenated allocated fit rows.
- Independently reconstructed the same 192 × 64 mean/variance arrays with a
  separate explicit accumulation formula (no shared helper call) and compared
  against the production helper:
  - helper vs independent **max abs diff = `0.0`**, **max rel diff = `0.0`**
    (predeclared tolerance `1e-10`/`1e-10`); within tolerance = `true`.
- Coverage/dimensions/finiteness/variance/allocation-correspondence checks all
  PASS:
  - exactly **192** unique dataset IDs in deterministic sorted order matching
    accepted allocation keys; exact accepted allocation grid (4 universes ×
    12 draws × 2 budgets × 2 N) verified;
  - `mean` and `variance` arrays shape `(192, 64)`, dtype `float64`, all values
    finite, all variances `> 1e-12`;
  - every allocation's dataset_id/allocation_id/budget/N metadata and
    segment bounds/length/participant-scan correspondence verified; entry order
    preserved; `used_for_fitting_or_selection_or_primary_endpoint=false`.
- Stored private immutable auxiliary archive (mode `0400`, owner-only):
  - relative path `.work/runs/p5b0-confirmatory/p5b0q/budget_local_reference_archive_private.npz`
  - schema `p5b0q-budget-local-reference-archive-v1`
  - keys: `dataset_ids`, `mean`, `variance`
  - SHA-256 `14ce89d546e03e9561c8b2f50010de9b817acdd72282f0d431d41db97ce283f3`
  - bytes `212,732`
  - metadata JSON `.work/runs/p5b0-confirmatory/p5b0q/budget_local_reference_archive_private.json`
    (mode `0400`), SHA-256
    `ff14423e3051df9da79cc73167f88d9518122ce0baf04906fe1c278e914bfb7f`,
    bytes `1,396`; metadata declares archive hash/bytes, accepted allocations
    hash, training-role manifest/target checksum hash, support 33–533, 192
    allocations, 64 ROI, training-only flags, prediction_token_created=false,
    uses `secondary_budget_local_nmse_only`, forbidden uses
    `fitting`/`model_selection`/`primary_common_reference_endpoint`.
  - Reloaded persisted archive through shared production verifier
    `verify_budget_local_reference_archive` and verified exact array equality
    to independent arrays; dataset IDs/order/hash/metadata/allocation
    correspondence all exact.

## 3. Superseding production binding and Stage E consumption

Both SHA-256 values and byte sizes above are bound in
`P5B0Q_EVALUATION_CONFIG.json` (`budget_local_reference` block: mode
`frozen_archive`, schema `p5b0q-budget-local-reference-archive-v1`,
`relative_path`, `sha256`, `bytes`, `metadata_relative_path`,
`metadata_sha256`, `metadata_bytes`, `allocations_sha256`, support `[33,533]`,
allocation count `192`, ROI count `64`). Production guard verifies the bound
files' actual hashes/sizes and metadata fields; Stage E `_load_budget_local_reference`
consumes only this verified frozen archive and metadata after prediction
freeze/target exposure, never reconstructing training caches after target
exposure. Synthetic fixture tests exercise the same frozen-archive verifier
with synthetic archives only. No scientific outcome scoring, target fitting or
reference-based model selection occurred.

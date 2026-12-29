# P5-B1 — Pre-Access Readiness and Reviewer-Observation Resolution

Status: **PASS — all pre-access readiness checks passed before opening any
locked-test payload.** Written before deriving/opening the locked-test allowlist
or any locked-test EEG/target source object. No locked-test or development
payload/outcome was opened during this gate; no scientific outcome scoring
occurred. Machine-readable private gate receipt:
`.work/runs/p5b0-confirmatory/p5b0q/p5b1_pre_access_checks_private.json`
(owner-only, outside Git). Package/config hashes and all checks below were
computed read-only from the verified start commit.

## 1. Authorization, repository and preservation state

- **Starting base commit:** `90dcb833b2994491475ef156a80fc87e8d169219`
  (accepted P5-B0-Q). The only change since the base at pre-access gate time is
  the authorized `CURRENT_STAGE.md` P5-B1 authorization record commit
  `88fc683c7e2fb99465034731421334e1ee0f8d41`; worktree clean, intended branch
  `codex/t0-transfer`, live remote `refs/heads/codex/t0-transfer` and
  `refs/pull/3/head` both matched local HEAD at gate time.
- P5-B0/P5-B0-R/P5-B0-Q receipts, accepted `run_04` artifacts and historical
  files preserved unchanged; no production P5-B1 authorization/readiness/
  allowlist/state existed before this gate.
- Explicit P5-B1 bounded one-shot locked-test internal confirmation is recorded
  in `CURRENT_STAGE.md`; development-role payload/outcomes remain prohibited.

## 2. Evaluation configuration/code-hash binding and reviewer observation 1

- Authoritative superseding evaluation config:
  `pilot/transfer/p5/P5B0Q_EVALUATION_CONFIG.json`; actual SHA-256
  `20a6c884b87fbdcc78f96d84eb754d17021dd5f5291456a81377ac20110010b8`
  matches the authorized exact value.
- Current evaluation code hashes verified against
  `P5B0Q_EVALUATION_CODE_HASHES.json` for:
  `p5b0_guard.py`, `p5b0r_provenance.py`, `p5b1_production_loader.py`,
  `p5b0_stage_c_test_qualification.py`, `p5b0_stage_d_prediction.py`,
  `p5b0_stage_e_scoring.py`, `p5b0_statistics.py`; all matched exactly. The
  preserved P5-B0/P5-B0-R config/code hashes remain unchanged.
- Production config envelope validation (`guard._validate_config_envelope`,
  non-synthetic) passed on the exact config bytes; guard execution failed
  closed at the expected missing-authorization error, proving it reached and
  validated the P5B0Q config binding path.
- **Reviewer observation 1 resolved:** the executable authorization guard binds
  `P5B0Q_EVALUATION_CONFIG.json` (`guard.DEFAULT_EVALUATION_CONFIG_PATH` and
  `p5b0r_provenance.DEFAULT_EVALUATION_CONFIG_PATH` both resolve to the P5B0Q
  config; `test_p5b0q.py` and `test_p5b0r.py` assert this binding). Residual
  textual mentions of the superseded `P5B0R_EVALUATION_CONFIG.json` remain only
  in historical docstring/error-message/authorization-prose strings
  (`p5b0_guard.py` lines 4/406, `p5b0r_provenance.py` line 6, and
  superseded-config prose lines in the frozen config). They do **not** control
  path selection, config hashing or guard validation; the frozen superseding
  config hash `20a6…10b8` and verified code hashes were preserved without code/
  config changes.

## 3. Accepted training provenance, reference archives and environment

- **Accepted `run_04` provenance** (`verify_training_provenance`) PASS:
  - public training receipt SHA-256
    `8ffde69661f037847a7682d70a887d0eced4909e77bcf86e6847500cdda0b9b0`
  - private execution receipt SHA-256
    `67d1b3686438aa0cb2c63f9181f2150bd974e12fff1d6e2f088be9c42abf7bb2`
  - fit manifest SHA-256
    `ec83c7dca039f23ce0a3fae14d330f1a45274574b013e347d1016809ec667e6d`
  - independent Stage B PASS report SHA-256
    `450cc92a6fd506a3888bcdb5c5ff317b9dc95526482d85dd1bbbfcd4a74acbf7`
  - reference variances SHA-256
    `41c7d4b3709061f55ade131a86a574b61710fdb034988ac03bd57961ab772991`
  - allocations SHA-256
    `abde39d6f78d2b73fbb3a46c952b8246de13709d5c98bb555caf0a7fbdfaaa89`
  - original readiness SHA-256
    `67a8819347d710eb31ff5e635f742301e5abff05d960b6b13f87a7481b03c57d`
  - **768/768** fit artifact file hashes/sizes exact; total artifact bytes
    `272,956,416`.
- **Frozen budget-local reference archive** verified against accepted
  allocations: 192 dataset IDs/64 ROIs; archive SHA-256
  `14ce89d546e03e9561c8b2f50010de9b817acdd72282f0d431d41db97ce283f3`
  (`212,732` B); metadata SHA-256
  `ff14423e3051df9da79cc73167f88d9518122ce0baf04906fe1c278e914bfb7f`
  (`1,396` B); metadata/allocations/role/forbidden-use checks passed.
- **Official source/release/checkpoint/environment:**
  - release metadata `.work/data/neurobolt-release.json` SHA-256
    `ae3a83c3f3c5862bcba8fa2bb65d433b87233ce5f7fab1e12e1c7c210b75014b`,
    `sha`/dataset revision `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`;
  - authorized local NeuroBOLT release source root verified present;
  - official NeuroBOLT code revision
    `b51b966516a9b0c0a87e6ee6a7b997101a443394`;
  - official CBraMod checkout HEAD
    `b9e961003214326972c567eff390e75b0287e32a`, `models` tree clean,
    `models/cbramod.py` SHA-256
    `caa7c5a0e4acd488a6f625b56f7b54dc4e7190d6b68ef5b76dff2cef86874a14`;
  - official checkpoint SHA-256
    `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`;
  - local verified environment matches historical contract exactly: Python
    `3.11.5`; torch module `2.12.1` / distribution `2.12.1+computecanada`,
    CUDA runtime `13.2`; NumPy `2.4.2` / `2.4.2+computecanada`; SciPy
    `1.17.0` / `1.17.0+computecanada`; pandas `2.3.3` / `2.3.3+computecanada`;
    MNE `1.12.1`. GPU node/device/autocast default verification is required
    again inside the isolated Stage C job (one NVIDIA RTX A6000, historical
    CUDA-autocast fp16 batch-16; no CPU fallback).
- **Absence of prior production state/outputs:** no
  `p5b1_authorization_private.json`, `p5b1_readiness_receipt_private.json`,
  `p5b1_locked_test_allowlist_private.json`, `stage_e_one_shot_state_private.json`,
  `stage_c_qualification_output`, `stage_d_prediction_output` or
  `stage_e_output` existed; existing private tree held only preserved P5-B0/
  P5-B0-R/P5-B0-Q artifacts and totaled `839,734,173` bytes.

## 4. Reviewer observation 2 — Historical target precision fidelity

Using **training-role targets only** (all 15 training scans/12 participants;
no locked-test/development payload opened), freshly decoded production-stage
release-direct targets were compared against historical accepted context cache
values produced by the approved preprocessing path:

- Release pickle ROI columns are already **`float32`** in the publisher release;
  historical context cache `bold` is `float32`, produced by
  `DataFrame -> drop global signal clean/raw -> to_numpy(dtype=np.float32)[valid]`.
- The production Stage E loader decodes release-direct targets via
  `DataFrame -> drop exactly the two global columns -> iloc[frames].to_numpy(dtype=np.float64)`.
  Because the source values are float32, this is an exact lossless promotion to
  float64, not a precision-changing cast.
- Over all 15 training targets (`544,320` selected elements):
  - fresh decoded `float64` vs historical `float32` promoted to `float64`:
    **max abs diff `0.0`**, max rel diff `0.0`, **0 differing elements**;
  - casting fresh `float64` to `float32` is **bitwise equal** to historical
    accepted `float32` targets for all 15 scans;
  - max abs diff of casted `float32` vs historical float64 is `0.0`.
- **Intended cast sequence (unchanged):** historical training/reference
  targets were cached from release-direct float32 ROI arrays then promoted to
  float64 for training/reference computation; production evaluation decodes
  release-direct float64 directly from the same float32 publisher columns, so
  the production scoring representation is numerically identical to the
  approved historical contract. No target-precision or methodology change was
  made; private detailed receipt SHA-256
  `0fef158219bf37e28978433c56fb9780529eea00ddb4c1d5e4d0fb0605a34abe`.

## 5. Pre-outcome independent verification tolerances frozen

Frozen before any outcome access (no later loosening permitted):

- Prediction coverage exact: all 768 artifacts × 8 authorized scans × 5
  participants × 501 support frames × 64 ROIs; artifact/file hashes and coverage
  exact.
- Target replay exact structure/checksum-before-decode/finite checks; same
  selected `(501,64)` support targets as Stage E.
- Independent metric replay tolerances: per-metric max absolute difference
  `1e-12`, max relative difference `1e-12`; scan/participant-macro,
  universe/draw aggregation and primary/supporting/secondary metric replay
  within `1e-12`; interaction max abs diff `1e-12`.
- Exact sign-flip: exact enumeration `2^5=32` patterns, one-sided/two-sided
  counts and exact rational p-values must match exactly.
- Bootstrap: deterministic seed `20261221`, `10000` participant-cluster
  resamples, `126` theoretical unique multisets; reported bootstrap statistics
  must match within `1e-12`.
- Scientific classification must match the exact frozen label string.
- Independent verification must be read-only and must not invoke Stage E again
  or create a second scientific scoring state/summary.

## 6. Planned peak storage, transfer and scheduler allocations (pre-launch)

- Existing private storage: `839,734,173` B.
- Conservative upper bounds from frozen schemas: Stage C EEG-only archive +
  receipts `≤33,909,824` B; Stage D 768 prediction files/manifest `≤1,587,281,920`
  B; Stage E summary/independent verification/logs `≤67,108,864` B; **planned
  peak private bytes upper bound `2,528,034,781` B** `≤5,000,000,000` B cap.
- New dataset transfer: computed after locked-test allowlist derivation from the
  bound release metadata sizes; cap `≤1,000,000,000` B and only exact authorized
  release objects if not already local (no development data).
- One A6000 GPU job for Stage C: planned walltime limit `00:20:00` = `1/3`
  allocated GPU-hours upper bound (`≤0.5` cap), one GPU, one requested CPU;
  exact runtime/cores/CPU-hours recorded in the resource ledger. CPU stages
  single-threaded/isolated; planned aggregate CPU allocation upper bound
  `≤1.5` core-hours (`≤8` cap). Zero new checkpoints/neural training/Ridge
  refits.

**Pre-access readiness result: PASS.** Only now may the immutable original
NeuroBOLT split be read for the sole purpose of deriving the locked-test
allowlist and creating the private v2 authorization/readiness/allowlist chain.

## 7. Post-readiness metadata-scope repair before any locked-test payload read

After this pre-access gate passed and the private authorization/readiness/
allowlist chain was created, the first isolated Stage C GPU attempt
(SLURM job `15452683`, elapsed 12 s) failed closed during release-metadata
validation with `ProductionLoaderError: release metadata sibling lfs SHA-256
missing`; its failure receipt was preserved at
`.work/runs/p5b0-confirmatory/stage_c_qualification_output/qualification_failed_private.json`.
The execution trace was empty: **no EEG/target source object was opened and no
locked-test payload was read** in that attempt.

Systematic root-cause inspection of the authorized original release metadata
(SHA-256 `ae3a83c3…0b14b`, 89 siblings) found 87 LFS source-object rows plus
two non-LFS non-source documentation rows (`.gitattributes`, `README.md`)
lacking `lfs` dictionaries; the frozen production metadata verifier requires
`lfs.sha256` on every sibling row. The historical P0/P3 pipeline consumed only
source-object rows. No participant/scan substitution, exclusion, CPU fallback
or methodological/precision change occurred, and the frozen evaluation
configuration/code hashes (`20a6c884…0010b8`; 7 evaluation files) were **not
changed**.

Resolution: the original release metadata was left untouched; a private
authorized locked-test release metadata subset containing exactly the **24
authorized source-object rows** (8 scans × `.set`/`.fdt`/target `.pkl`) copied
verbatim from the original metadata (same dataset revision `dcec0d2c…7ea4`,
all with valid published LFS SHA-256/sizes; parent original metadata SHA-256
`ae3a83c3…0b14b` bound) was created at
`.work/runs/p5b0-confirmatory/p5b1_private/locked_test_release_metadata_private.json`
(SHA-256 `782b58d0e47b352811bb83902046d3eeef27746de478758d21be7935db0543d0`,
`7,588` bytes). Private authorization/readiness were superseded to bind this
exact metadata subset/path/hash (new authorization SHA-256
`562d819ffc67b2d3a2a9761f39b80a2c3988f96f2864dea48d8daf17886e7f30`, readiness
SHA-256 `005c0735d04e02aa4318955e36a3a5bf6a60a7a8ca1a4b7ad33e897cd178b218`;
prior authorization/readiness preserved in private failed-attempt history),
while allowlist SHA-256
`56e32f1463158aef770dee8d04e306fc72e1551f853fd8c039de47b56c7bf54f` and all
frozen evaluation code/config hashes remain unchanged. The complete relevant
synthetic/adversarial regression suite was rerun after conformance (27/27 PASS
in 64.732 s, with active private auth files temporarily held aside so the
historical authorization-absent fail-closed tests execute, then restored
byte-identical). Stage C will be retried into a fresh preserved output namespace
only after renewed guard preflight; the failed attempt receipt remains
preserved, and no locked-test payload was exposed by the failed attempt.

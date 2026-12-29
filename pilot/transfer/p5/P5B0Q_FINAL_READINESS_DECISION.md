# P5-B0-Q — Final Readiness Decision and Stop Record

Status: **P5-B0-Q COMPLETE — bounded real training-only production fidelity
qualification PASS; recommendation: GO for separate future P5-B1 authorization
review, subject to the explicit conditional blockers below. STOP after P5-B0-Q.
Production P5-B1 is NOT AUTHORIZED and NOT EXECUTED; no locked-test/development
data or scientific outcome was accessed or scored; no production P5-B1
authorization/readiness/allowlist or `PredictionFreezeToken` was created.**
Starting commit: `e52686d8b0469f519d9de9591957ea0d7d777f35` on
`codex/t0-transfer` (draft PR #3).

## 1. Decision and numerical basis

All predeclared P5-B0-Q qualification criteria passed with zero tolerance
failures using only the existing 12-participant/15-scan discovery training
role:

1. **Historical audit / freeze** — audited sealed P0/P3 feature code,
   environments, official CBraMod source/checkpoint and current production
   loader; froze selection, historical CUDA-autocast inference settings,
   tolerances and resource caps before fresh extraction in
   `P5B0Q_CONFIG.json` (SHA-256
   `1ada13fa1db61e9f648ae75b8c9d09b4d11647bdc29f02c002be83ddc656afa8`) and
   `P5B0Q_PRE_EXECUTION_FREEZE.md`. Selected 3 training scans from 3 distinct
   participants by deterministic metadata-only rule (both available recording
   lengths; anonymized index hashes `6de89c2d0ec6`, `f19c6e30496a`,
   `90452816af9b`); no selection used features/targets.
2. **Real parser and historical reference extraction** — real MNE EEGLAB
   `.set/.fdt` parsing after source-object checksum verification succeeded on
   the 3 selected training scans; locked 26-channel order, 250→200 Hz
   event-preserving resampling, R149 triggers (575 events; 567 selected frames,
   420±2), source lengths `241500/241499`, support 33–533 and discrete metadata
   matched historical reference exactly. Centered waves and band-power from
   waves matched the sealed historical reference functions with **max abs diff
   `0.0`** (exact equality, float32 `(567,26,3200)` waves and `(567,520)`
   band-power).
3. **Fresh feature parity** — one scheduler-compliant isolated NVIDIA RTX A6000
   GPU job (`15449326`) under verified historical environment
   (Python 3.11.5; torch `2.12.1`/`2.12.1+computecanada`, CUDA 13.2; NumPy
   `2.4.2+computecanada`; SciPy `1.17.0+computecanada`; pandas
   `2.3.3+computecanada`; MNE `1.12.1`) reproduced historical
   `torch.inference_mode()` + `torch.autocast("cuda")` default fp16 batch-16
   pretrained CBraMod inference with checkpoint SHA-256 `0792cb80…157178` and
   encoder state SHA-256 `077f9978…aefe438` unchanged before/after. Against
   accepted historical caches over all 567 frames and 501 support frames:
   - both `band_power` (520-d) and `pretrained_cbramod` (800-d) had exact
     shapes/dtypes (fresh/historical float32), **max abs diff 0.0, mean abs
     0.0, RMSE 0.0, relative RMSE 0.0, training-standardized max/mean/RMSE
     0.0**; cosine `≈0.9999999999999` (floating dot/norm rounding on identical
     arrays);
   - all 520 + 800 per-dimension checks passed (`elementwise_pass=true`,
     all discrepancies 0.0; full public per-dimension metrics in
     `P5B0Q_FEATURE_PARITY_PER_DIMENSION.json`, SHA-256
     `63ec16cd6ade982ad99568fdb43d020c3d1e1fb617f10922a22098df7f3496ec`);
   - training standardization used all 15 training scans × 501 support frames
     (`8,505` rows, `ddof=0`); zero tolerance failures. Fresh feature archive
     SHA-256 `43d6bc9a49dd173a4f4f6344109a03313e979f5b65d38ec953fa41f74e946140`
     (`9,013,176` B).
4. **All-768-config prediction parity** — verified all 768 accepted `run_04`
   frozen fit artifacts (384 band-power/384 CBraMod; 384 per budget 720/1440;
   384 per arm A/C-fixed; all 768 hashes/sizes exact, `272,956,416` B total)
   and compared predictions from accepted historical features versus fresh
   features on the 3 selected training scans over all 567 frames and 501
   support frames using the identical Stage D float64 formula. **Max abs diff
   0.0, max RMSE 0.0, max relative RMSE 0.0, max relative elementwise 0.0;
   tolerance failures 0/768 on both frame sets.** Numerical parity only: no
   targets/outcomes/accuracy/NMSE interaction/scientific comparisons, no refit
   or model modification.
5. **Target parser + frozen budget-local reference archive** — real
   release-direct target parser/QA exercised on all 15 training-role targets
   with checksum-before-decode trace order; exactly two global columns + 64
   ordered ROI columns matching ROI digest `4dfb892b…ea443`; row counts 575,
   selected `(567,64)` finite; production float64 cast float32 bitwise equal
   to historical accepted float32 targets with direct max abs diff `0.0`;
   **no production prediction-freeze token created**. Computed and
   independently reconstructed all **192** allocation budget-local reference
   means/variances (64 ROI, population mean/variance `ddof=0`, support 33–533):
   helper-vs-independent max abs/rel diff `0.0`/`0.0` (cap `1e-10`), exact
   accepted-allocation coverage/correspondence/bounds/budget and variance floor
   checks; stored private immutable archive SHA-256
   `14ce89d546e03e9561c8b2f50010de9b817acdd72282f0d431d41db97ce283f3`
   (`212,732` B) and metadata SHA-256
   `ff14423e3051df9da79cc73167f88d9518122ce0baf04906fe1c278e914bfb7f`
   (`1,396` B) as auxiliary secondary-denominator material only — never used
   for fitting, model selection or primary common-reference endpoint.
6. **Superseding production configuration and verification** —
   `P5B0Q_EVALUATION_CONFIG.json` (SHA-256
   `20a6c884b87fbdcc78f96d84eb754d17021dd5f5291456a81377ac20110010b8`)
   supersedes P5-B0-R config `055adc75…4c7698` while preserving original
   P5-B0 config `400edf6f…d08ee3`, P5-B0-R config/code and all historical
   receipts; it binds verified historical CUDA-autocast inference environment/
   settings, frozen budget-local archive/metadata SHA-256/bytes and allocation
   correspondence, accepted training config/receipts/fit manifest/independent
   PASS report/reference variances/allocations, superseding evaluation code
   hashes, immutable split provenance, prediction-before-target isolation
   contract, exclusive one-shot scoring state and fail-closed production
   authorization requirements. Production loader dispatches historical
   CUDA-autocast fp16 pretrained CBraMod while preserving the original CPU
   implementation (`encode_cbramod_features`) for historical/synthetic
   compatibility and refusing CPU fallback in production. Stage E consumes the
   verified frozen budget-local archive rather than reconstructing training
   caches after target exposure. Final verification: **9 changed/new modules
   compiled PASS; complete synthetic/adversarial suite 27/27 tests PASS in
   61.829 s** (8 preserved P5-B0 training + 15 P5-B0-R adversarial + 4 new
   P5-B0-Q tests), including full C/D/E sequence, fail-closed production
   envelope without authorization files, tampered archive/config/inference
   rejection, legacy CPU preservation and read-only real 768-artifact +
   archive binding verification.

## 2. Resource, preservation and isolation confirmation

- Caps satisfied: 3 fresh training scans (≤3); GPU actual `0.01861` / requested
  upper bound `0.16694` GPU-hours including transparent failed launcher attempt
  (≤0.25); known CPU process time `~0.032` core-hours, conservative bound
  ≤0.25 core-hours (≤2.0); private storage `839,722,454` B (≤5,000,000,000 B);
  zero dataset transfer/checkpoints/neural training/refits/scientific scoring.
- All historical private attempts/artifacts preserved; accepted `run_04`
  artifact hashes/sizes verified exact and byte-identical; original P5-B0/
  P5-B0-R configs/receipts unchanged; no production P5-B1 authorization,
  readiness or locked-test allowlist file exists; no locked-test/development
  data or private test manifest was opened; no real scientific outcome exists.
- Deliverables: `P5B0Q_HISTORICAL_FEATURE_AUDIT.md/.json`,
  `P5B0Q_PRE_EXECUTION_FREEZE.md`, `P5B0Q_REAL_PARSER_VERIFICATION.md`,
  `P5B0Q_FEATURE_PARITY_REPORT.md`, `P5B0Q_PREDICTION_PARITY_REPORT.md`,
  `P5B0Q_TARGET_AND_REFERENCE_VERIFICATION.md`, `P5B0Q_RESOURCE_LEDGER.md`,
  `P5B0Q_FINAL_READINESS_DECISION.md`, `P5B0Q_CONFIG.json`,
  `P5B0Q_EVALUATION_CONFIG.json`, `P5B0Q_VERIFICATION_RECEIPT.json`,
  `P5B0Q_FEATURE_PARITY_PER_DIMENSION.json`,
  `P5B0Q_EVALUATION_CODE_HASHES.json`, public-safe code
  `p5b0q_qualification.py`, `p5b0q_parity.py`,
  `p5b0q_gpu_extract.sbatch`, updated loader/guard/stage-E/provenance and
  tests.

## 3. Recommendation for separate P5-B1 authorization and remaining conditions

**GO recommendation for separate explicit reviewer authorization of a bounded
one-shot P5-B1 confirmatory evaluation**, because all postextraction/real-data
qualification parity checks passed numerically with zero failures. This is a
technical readiness recommendation only, not authorization and not a scientific
confirmation claim. Before any future P5-B1 execution, the separate
authorization/readiness chain must still:

1. explicitly authorize locked-test access per `CURRENT_STAGE.md` and install
   the private `p5b1-authorization-v2`, `p5b1-readiness-receipt-v2` and
   `p5b1-locked-test-allowlist-v2` files binding the new
   `P5B0Q_EVALUATION_CONFIG.json` hash, current superseding code freeze digest,
   accepted P5-B0 hashes, release metadata SHA-256, source/CBraMod revisions/
   checkpoint hash, exact immutable-split allowlist derivation, and Stage E
   `prediction_manifest_sha256`;
2. provide and bind the authorized production source root and locked-test
   release metadata file path/SHA-256; no production authorization/allowlist
   was created in P5-B0-Q and the real locked-test source objects were not
   opened;
3. preserve one-shot operational governance: Stage C EEG-only qualification
   (no target access), Stage D complete prediction hash freeze before any
   target access, Stage E checksum-before-decode target QA/one-shot scoring
   using the frozen budget-local archive, no participant/scan substitution or
   outcome-dependent exclusions, and no silent rerun after technical failure
   following target exposure;
4. reverify no code/config/source/dependency/artifact drift before launch
   (any change invalidates affected receipts and requires fresh review), and
   refresh public-safe documentation/registries without publishing test
   identifiers, predictions, targets or coefficients; and
5. retain P5-A's bounded n=5 limitations (minimum exact one-sided sign-flip
   p=0.03125 / two-sided p=0.0625, at most 126 distinct bootstrap multisets, no
   external-cohort or adequate-power claim; technical failure is not scientific
   falsification). P4-S0 NO-GO remains accepted/preserved; no ds006040/
   ds003768 acquisition/access or ACM MM modification is authorized.

## 4. Stop

**STOP after P5-B0-Q.** Commit/push only verified public-safe deliverables and
code/tests/config on `codex/t0-transfer`; verify live remote HEAD and PR #3;
wait for separate explicit reviewer authorization before any future P5-B1
locked-test access or execution. Do not automatically open locked-test/
development data, create production P5-B1 authorization/allowlist files, rerun
fits or score scientific outcomes.

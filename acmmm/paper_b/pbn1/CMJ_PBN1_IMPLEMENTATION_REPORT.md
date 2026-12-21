# PB-N1 Implementation Report — Budget-Preserving Temporal Acquisition Engine

**Final status:** **`IMPLEMENTATION_VERIFIED`**
**Stage:** PB-N1 — synthetic implementation stage; no real data, private caches, HMC evaluation, external dataset downloads, model fitting, tuning, TTA, SIGReg, CMJ-R1 or subsequent PB stages were used.

## 1. Frozen specification and reference inspection

- Frozen specification/config: `CMJ_PBN1_SPEC_FROZEN.json` SHA-256 `5a51f970b5741e32b7b0fcd0d7e895cd8e4e0f4bc556d9d9cb31d545e88b4c10`; status `FROZEN_BEFORE_EXECUTION`; frozen before production/test/replay execution.
- Reference semantics inspected strictly for implementation fidelity (public source; no baseline reproduction and no copies committed):
  - **CAPE** `https://github.com/dzungdinhh/CAPE` @ `cd983aecee5e71fd7059796ee27d487fa88ddbf7`: `cape/scoring.py` SHA-256 `c2e87b57119e0822936604620d2870f4d9dac8f27ba6573d93a4b8cf4f82e8a9` (temporal prefix/future masking, effective available-past/plan masking, acquisition cost over new planned features), `cape/deployment.py` SHA-256 `93c0f010cf8db9acb31c603fcbb0a75d4810eab852f6d2dfa897139070a6d899` (availability/masks, future-time restriction, earliest-new-feature mask update).
  - **GDFS** `https://github.com/iancovert/dynamic-selection` @ `e2b6f7403fdac4d217ac2ec5dea96acd60240b60`: `dynamic_selection/greedy.py` SHA-256 `a9e4b266880625627081840db5b84f8e3781b646d5f793c51bcd7496f3eedadc` (observed-input masking with binary feature mask before selector/predictor; mask accumulation and repeat penalty).

## 2. Implementation modules

- `pbn1_schedule.py`: `periodic_schedule`, `total_cost`, `modality_counts`, `is_valid_exchange`, `apply_exchange`, `enumerate_valid_exchanges`; schedule `A[t,0]=1`, `A[t,m]=1 iff t % stride[m] == phase[m]`; exact exchange rules/tie conservation/invariants; canonical enumeration order lexicographic `(t,s,m)`.
- `pbn1_history.py`: `build_history` pre-decision `H_t` containing cheap observations/mask through `t`, previously acquired expensive observations/mask strictly before `t`, zero elsewhere (including current-time expensive and future), times, costs and known reference schedule; no label parameter.
- `pbn1_predictor.py`: `generate_fixture` (PCG64 draw order `W,V,X,labels`), `masked_observations` (`np.where(A!=0,X,0)`), `predict_logits` (`h_t=0.8*h_{t-1}+sum_m(A[t,m]X[t,m])@W[m]`, `logits_t=h_t@V`, zero initial state), stable `per_step_cross_entropy` and `sequence_loss`; labels accepted only by loss.
- `pbn1_utility.py`: `baseline_evaluation`, `evaluate_exchange`, `exhaustive_exchange_utilities`; every valid exchange recomputes the complete recurrent trajectory and reports `Delta(t,s,m)=L(A)-L(A')`; no learned policy or adaptive rollout.
- `run_pbn1_production.py`: generates frozen synthetic primary/zero-information/hand/tiny fixtures and `CMJ_PBN1_PRODUCTION_RESULTS.json`.
- `test_pbn1.py`: synthetic unit tests and unit-test receipt.
- `independent_replay.py`: standalone reference implementation with no production imports.

## 3. Synthetic verification results

- **Primary fixture:** `T=48, M=3, D=8, hidden=16, classes=4`, costs `[1,4,10]`, strides `[1,4,6]`, phases `[0,0,0]`; PCG64 seeds `2027/2028/2029`. Schedule counts `[48,12,8]`; total cost `176.0`; valid single exchanges **338 per seed = 1,014 total** (canonical order exact). Baseline mean CE losses: seed2027 `1.789453905161`, seed2028 `2.454865530524`, seed2029 `2.421723432579`; maximum absolute per-seed exchange utility: `0.219253393319`, `0.290018817226`, `0.139973085501` respectively.
- **Zero-information modality controls (seed 2027):** zeroed modality 1: `198` exchanges, max `|Delta| = 0.0`; zeroed modality 2: `140` exchanges, max `|Delta| = 0.0` (both within frozen `1e-12` bound).
- **Hand-constructed fixture** (`T=4,M=2,D=1,H=1,C=2`, exchange `(t=1,s=3,m=1)`): beneficial labels delta `0.239267019530` (L original `0.551592388181`, candidate `0.312325368651`); harmful labels delta `-0.480732980470` (L original `1.051592388181`, candidate `1.532325368651`).
- **Tiny enumeration fixture** (`T=6,M=3,D=2,H=3,C=3`, seed `2027`): `5` valid exchanges, baseline loss `2.909056857580`; deterministic replay identical.
- **Unit tests:** **11/11 PASSED**, covering cost/count conservation, invalid-action rejection, history invariance to future/unobserved payload perturbations, predictor invariance to masked payload changes, label isolation, identical pre-exchange logits, zero-information modality zero utility, hand beneficial/harmful exchanges, recurrent downstream effects, tiny exhaustive enumeration/deterministic replay, and frozen spec check. Receipt: `CMJ_PBN1_UNIT_TESTS_RECEIPT.json` SHA-256 `4ec99db5de1891a955c038bc9bd49dce6b76393c10a616f7c0b1d6f0f886a2e5`.
- **Independent replay:** **`IMPLEMENTATION_VERIFIED`**, **16/16 checks passed**, failure_count `0`, no production imports; exact schedule masks/counts/canonical ordering and exact histories/prefix invariants; **3074 numeric comparisons / 6771 elements** over primary/tiny/hand/zero-info checks; maximum absolute error `0.0`, maximum relative error `0.0`, maximum normalized tolerance error `0.0`, tolerance violations `0` vs frozen `atol=1e-10, rtol=1e-10`. Receipt hashes: `CMJ_PBN1_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `b1ba7c11267486747c7c96d151a1af973e78e9bb2c9bb8998b78f05163dc82cb`; `CMJ_PBN1_VERIFICATION_RECEIPT.json` SHA-256 `b1ba7c11267486747c7c96d151a1af973e78e9bb2c9bb8998b78f05163dc82cb`.
- **Unresolved discrepancies:** none.

## 4. Resource consumption (actual)

- CPU: production `0.000259711` core-h, unit tests `0.000147712` core-h, independent replay `0.000259527` core-h; **total `0.000666950` core-h** (`2.401020` CPU-seconds; cap `1` core-hour).
- GPU: `0` h (cap `0`). Dataset/checkpoint acquisition: `0` B (cap `0`). Peak RSS: `175296` KB.
- Temporary public-reference inspection material: `24500` B (`24,500` B; cap `100,000,000` B; not committed). Public PB-N1 artifacts measured before final receipts: `438192` B (<`5,000,000` B cap).

## 5. Artifact hashes

- Specification: `CMJ_PBN1_SPEC_FROZEN.json` SHA-256 `5a51f970b5741e32b7b0fcd0d7e895cd8e4e0f4bc556d9d9cb31d545e88b4c10`
- Production results: `CMJ_PBN1_PRODUCTION_RESULTS.json` SHA-256 `143c2315bd5a90dffd24ec3d2af119a48e9b422245c4c09cdf56b56e9677e92c`
- Unit tests receipt: `CMJ_PBN1_UNIT_TESTS_RECEIPT.json` SHA-256 `4ec99db5de1891a955c038bc9bd49dce6b76393c10a616f7c0b1d6f0f886a2e5`
- Independent replay receipt: `CMJ_PBN1_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `b1ba7c11267486747c7c96d151a1af973e78e9bb2c9bb8998b78f05163dc82cb`
- Verification receipt: `CMJ_PBN1_VERIFICATION_RECEIPT.json` SHA-256 `b1ba7c11267486747c7c96d151a1af973e78e9bb2c9bb8998b78f05163dc82cb`
- Module/replay hashes are recorded in `code_and_artifact_hashes` in the verification receipt.

**STOP after PB-N1.** No further stage, scientific decision or recommendation is made here.

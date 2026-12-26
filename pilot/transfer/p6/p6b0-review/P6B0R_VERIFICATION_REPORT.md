# P6-B0-R — Verification Report and Audit Decision

## Decision

**`AMENDMENT_REQUIRED`** — researcher review/approval of proposed amendments A1–A4 is required before P6-B1 authorization. P6-B0 is preserved as completed planning work; **no substantive amendment was applied** and **P6-B1, P6-C, P6-D and all P7 stages remain NOT AUTHORIZED**. P6-B0-R executed no real feature extraction, target decoding, scientific fitting/scoring, GPU job, payload acquisition, checkpoint download or shared-environment modification.

## 1. Frozen P6-B0 preservation and P6-B0-R artifact identity

- **P6-B0 preserved byte-identically:** independent verifier confirms no diff in `pilot/transfer/p6/p6b0/` against verified closeout commit `82d7e102b787932a010ec5d8ecf5ec9e5b538866`; frozen config `3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92`, manifest `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`, P6-B0 verification receipt `0431d133569fa71966cd28fdade71678349513aaa0f541d5412d830e8c4ade1f` unchanged. Historical P6-A1/P7-A1a artifacts and P7-A1a `TECHNICAL_NO_GO` preserved.
- **P6-B0-R key artifacts:** `P6B0R_SYNTHETIC_AUDIT_RESULTS.json` SHA-256 `5466a7c19c4d2577bc59df587225d120067f40fb773671f7de592d1b03a14b8e`; `p6b0r_audit_core.py` `81d96bb9b7cc03ebb4942eb64070acf8026dc027ad729ffca9ccc609697ea390`; `test_p6b0r.py` `4cc298e623683db858b476cd8a662dbc0726d269333af9ce1d7bc945141126f3`; `p6b0r_independent_verify.py` `11f386b9adf8c21446f55dfc8a933b5922a5bacd58a741bdf4c5727f7a1b9b66`.
- **Required deliverables present under `pilot/transfer/p6/p6b0-review/`:** statistical validity audit, calibration-support audit, implementation/resource audit, proposed protocol amendments, verification report, verification receipt, next-stage proposal; plus scientific claim audit, source references, synthetic audit results/core utility, tests and independent verifier.

## 2. Fresh verification evidence

### 2.1 Production synthetic suite and independent verifier

- **Production tests:** `python3 pilot/transfer/p6/p6b0-review/test_p6b0r.py` → **Ran 12 tests in ~0.11 s, OK, exit 0**; covers sign-matrix/enumeration counts, exact sign-flip arithmetic, Holm golden/failure, bounded correlated-null smoke, calibration overlap13/51/52 and 419-step invariance, bridge-inclusive counts20,736/34,992/475,632, storage/bridge correction, P6-B0 preservation, SVD-reuse/sklearn and historical-style parity, fixed-df stability, PCA train-only/rank-cap/parity, reference-variance invariance and results JSON consistency.
- **Independent verifier:** fresh `p6b0r_independent_verify.py` result **PASS — 102 checks / 0 failures** (`P6B0R_VERIFICATION_RECEIPT.json`), decision `AMENDMENT_REQUIRED`. Category counts: preservation5, results3, statistical18, calibration21, resource10, readout5, deliverables13, decision5, claim4, implementation7, amendments9, public_safety1, synthetic1. Verifier independently recomputed exact sign-flip counts (`1/32`,`2/32`,`1/4096`,`2/4096`), calibration overlap labels/counts and 419-step invariance, base/bridge counts and storage formulas, sklearn/SVD readout parity, effective-df trace identity, PCA train-only invariance, P6-B0 byte preservation and public safety; ran the production test suite fresh.
- **Bounded synthetic audit run (`p6b0r_audit_core.py --n-sims 2500`):** wall `32.05 s`, process CPU `31.78 s`, max RSS `343.95 MB`; deterministic synthetic arrays only.

### 2.2 Statistical audit evidence

| ρ within-fold | Mean single-test rejection at nominal 0.05 | Holm family-wise rejection at nominal 0.05 | All-12-negative rate per hypothesis |
|---:|---:|---:|---:|
| 0.0 (independent sanity) | 0.0494 | 0.0412 | 0.00028 |
| 0.5 | **0.1310** | **0.2792** | 0.00392 |
| 0.8 | **0.1733** | **0.4824** | 0.01388 |
| 0.95 | **0.1988** | **0.6012** | 0.03200 |

Independent verifier confirms reported values and enumeration arithmetic. The frozen P6-B0 primary supported-claim rule (`Holm-adjusted one-sided exact sign-flip p≤0.05`) is **not valid as formal confirmatory FWER inference**: 12 participant interactions share four outer models/training universes with substantial overlap; `2^12` enumeration is arithmetically exact under an assumed sign-invariance null, not statistically exact under correlated errors. Holm controls FWER only for valid component p-values. Simulation characterizes potential miscalibration, not proof about real-data correlation or validity. Proposed A1 replaces confirmatory p/FWER gate with assumption-conditional exploratory effect-size/consistency rules and explicitly labeled sign-flip/Holm sensitivity (not applied).

### 2.3 Calibration-support evidence

- Synthetic index fixtures (canonical spacing420 and one419-step variant) confirm historical aligned labels `8..574` and support labels `41..541` (501 frames); verifier independently confirms overlap membership.
- **Frozen P6-D `calib64_disjoint` is infeasible as specified:** among proposed labels `8..39`+`542..573`, **13 frames overlap the evaluated support-window union**: `34..39` (6 pre) and `542..548` (7 post); only **51/64** are raw-window-disjoint. Maximum raw-window-disjoint off-support set is **52 frames = labels `8..33`+`549..574`**. A naive `567−501=66` assumption is therefore false. Even the 51/52 raw-window-disjoint frames are coupled to scored support frames through full-record 250→200 Hz resampling, full-record 0.5-Hz FIR (length1321≈6.605s), and UBM full-record RobustScaler; no off-support frame is preprocessing-independent. Proposed A2 removes `calib64_disjoint` (recommended), or optionally relabels a 52-frame edge diagnostic explicitly non-independent; primary P6-B1 is unchanged.

### 2.4 Implementation/resource evidence

- **Bridge-inclusive matrix independently verified:** **20,736 outer fits, 34,992 inner partitions, 475,632 Ridge solves or equivalent** (base17,280/29,808/404,784 + bridge3,456/5,184/70,848). Frozen config machine-readable projections record only base counts/raw storage and must be updated in approved amendment A3/P6-B1 config.
- **Storage defect corrected in audit:** historical array-convention artifact recalculation gives base fit artifacts `7,915,221,504 B`, bridge fit artifacts `1,905,776,640 B` (resource-plan bridge estimate understated by `308,219,904 B` due primary-average-dimension assumption), refined bridge-inclusive raw total **`20,109,934,944 B`** vs P6-B0 stated `20,054,369,376 B` (`+55,565,568 B`); proposed40 GB cap retains ~19.89 GB raw headroom. Cache raw `315,750,240 B`; predictions base `8,310,988,800 B` + bridge `1,662,197,760 B`.
- **Readout parity/profile:** SVD-reuse path across representative shapes (max n=1440,d=1536) matches independent sklearn StandardScaler+Ridge(solver="svd",fit_intercept=True) with max prediction/coefficient diff `0.0`; historical uncentered style differs only ~`1e-14`; PCA128 parity explained ratio max diff `8.67e-19`; fixed-df bisection max achieved relative error `3.70e-16` across synthetic rank-deficient/collinear/zero-variance/extreme spectra, all finite positive α. Profile-derived fit SVD CPU ≈`2.56 CPU-h` (conservative P6-B1 total estimate ≈`6.84 CPU-h`), well below proposed24 core-h cap but must be re-profiled by predeclared real-data smoke gate. No production P6-B1 extractor/cache validator/fit driver exists yet; smoke gate is proposed in implementation audit §6, not executed.
- **Scientific claim audit:** P6-B0 mostly preserves boundaries; proposed A4 makes explicit bundled representation-family vs isolated architecture/pretraining/regularization/preprocessing effects, restricts architecture-matched pretraining claims to F1/F2 P6-C only, preserves UBM overlap/Brain-OF discrepancy/CC BY-NC/Track-B-not-qualified limitations, removes confirmatory/causal/independent overclaims and preserves P7-A1a NO_GO/deferrals.

## 3. P6-B0-R resource accounting (actual)

- **Caps:** ≤4.0 CPU-core-hours; ≤500 MB new private storage; 0 GPU; 0 real feature extraction/target decoding/scientific fitting/scoring; 0 payload; 0 checkpoints; shared-env edits0.
- **Observed/conservative:** private review root `16,523 B` apparent (`500 KiB` block usage reported by `du -sh`; plus final verifier receipt updates only inside Git/public review dir), containing audit logs/startup hash receipt only; public scripts/docs under Git. Bounded synthetic audit run wall `32.05 s` (CPU `31.78 s`, RSS `344 MB`); production test run CPU ~`1.05 s`; independent verifier run CPU ~`1.8 s`; conservative total including all failed/superseded attempts and interactive work **<0.25 CPU-core-hours** (cap4.0), storage **<0.5 MB** (cap500 MB). Failed attempts preserved privately: audit-core attempt1 failed on a scalar-vs-array counter bug (fixed), test attempt1 failed on overly tight synthetic parity tolerance `1e-10` (actual diff `5.98e-10`; tolerance adjusted to `1e-8` while smoke gate remains `1e-5`, no methodology change), verifier attempt1 failed only on missing self-generated receipt (subsequent run PASS); audit-core also corrected N-count factor in runtime estimate before final results hash. No raw/feature/target/checkpoint files in private review root.
- **Fresh quota note:** existing P6-A1 private storage/environments untouched; public worktree clean before commit.

## 4. Unresolved blockers and required next action

- **Do not authorize P6-B1 under the current frozen SAP/protocol:** researcher must approve/revise/reject proposed amendments A1 (statistical inference/progression), A2 (calibration intervention removal/labeling), A3 (bridge-inclusive resource correction + predeclared smoke gate), A4 (claim-boundary wording). No amendment applied; P6-B0 remains preserved.
- P6-B1/C/D/P7 are **NOT AUTHORIZED**; P6-B1 also requires production extraction/cache/fit drivers, independent replay implementation, fresh pre-access receipts, approval of proposed caps and mandatory smoke gate PASS. P6-C restricted F1/F2 five seeds; P6-D calibration64 removed/relabeled; UBM/Brain-OF limitations and P7-A1a NO_GO/P7-A1a-R/P7-A1b deferral preserved. **STOP after P6-B0-R.**

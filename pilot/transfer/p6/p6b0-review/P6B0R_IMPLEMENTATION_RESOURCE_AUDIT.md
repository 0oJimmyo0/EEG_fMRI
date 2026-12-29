# P6-B0-R — Implementation and Resource Readiness Audit

Status: **independent read-only audit of frozen P6-B0 utilities, historical readout implementations and bridge-inclusive resource arithmetic, plus bounded synthetic profiling; no real feature extraction, target decoding, scientific fitting/scoring, GPU, payload or checkpoint access.** Decision contribution: **`AMENDMENT_REQUIRED`** because machine-readable P6-B1 resource projections and predeclaration details require researcher-approved correction before authorization, while primary matrix arithmetic is verified with specific corrections below. P6-B0 artifacts are unchanged; proposed amendments are in `P6B0R_PROPOSED_PROTOCOL_AMENDMENTS.md`.

## 1. Audited frozen artifacts and historical implementations

- **Frozen P6-B0 preserved byte-identically:** `P6B0_FROZEN_CONFIG.json` SHA-256 `3ef118584accb3e46152afc2d6a12351edb150bb0a41ce3a47529c476f3bab92`; `P6B0_ALLOCATION_MANIFEST.json` `692ff8d12b58274d1e4c2ac905ab1c0bd8f951e79edae36676e0f6f7ae44215b`; P6-B0 verification receipt `0431d133…`; SAP/mechanistic/resource plans unchanged. P6-B0 protocol/reference utilities and independent verifier reread read-only.
- **Historical readout implementation:** `pilot/transfer/p5/p5b0_fitting.py` (`prepare_svd`, `ridge_coefficients`, `predict_from_params`, `effective_df`, `solve_alpha_actual_for_df`, `complexity_mapping`, `arm_a_inner_selection`, `fit_dataset_family`, `training_reference_variances`) and `pilot/transfer/p5/p5b0_config.py` audited against P6-B0 SAP/protocol. Historical P5 Stage A `run_04` executed 768 outer fits /1,152 inner partitions in `103.007 s` wall on 8 workers (`0.2289` allocated CPU-core-h; avg artifact `272,956,416/768 = 355,412 B`).
- **Synthetic profiling/results:** `p6b0r_audit_core.py`, `P6B0R_SYNTHETIC_AUDIT_RESULTS.json`; bounded run wall `32.05 s`, process CPU `31.78 s`, max RSS `343.95 MB` (scripts/tests only; private logs preserved outside Git). No private signals/targets read.

## 2. Bridge-inclusive matrix arithmetic (verified)

Independent formula audit (`matrix_resource_audit`) gives:

| Component | Configurations / counts | Formula |
|---|---:|---|
| Base 19ch primary ordered (6 families × 432 allocations) | 2,592 | 4 folds×12 draws×3 budgets×3 N×6 reps |
| Base global/native pooling Arm A/Arm C (5 families ×432×2) | 4,320 outer fits | 2,160 per arm |
| Base PCA controls (2 ranks×6 families×432) | 5,184 | Arm A extended-grid only |
| **Base total outer fits** | **17,280** | primary A/H/C 7,776 + global 4,320 + PCA 5,184 |
| **Base inner partitions** | **29,808** | primary A 7,776 + global A 6,480 + PCA 15,552 |
| **Base Ridge solves/equivalent** | **404,784** | primary A 103,680 + H 2,592 + C 2,592 + PCA 207,360 + global A 86,400 + global C 2,160 (count convention per config: 3 inner×13 α+1 outer for extended/PCA; 1 outer for H/C) |
| Historical 26ch bridge (C1/C2/F1/F2, Arm A extended + Arm C fixed) | **3,456 outer fits** | 4 families×432 allocations×2 arms; Arm A1,728 + Arm C1,728; inner5,184; solves70,848 (Arm A1,728×40 + Arm C1,728) |
| **Bridge-inclusive total outer fits** | **20,736** | 17,280+3,456 |
| **Bridge-inclusive total inner partitions** | **34,992** | 29,808+5,184 |
| **Bridge-inclusive total Ridge solves/equivalent** | **475,632** | 404,784+70,848 |

**Finding (resource-traceability defect):** the frozen `P6B0_FROZEN_CONFIG.json` machine-readable `planned_stage_resource_projections.P6_B1` records only the **base** counts `17,280 / 29,808 / 404,784` and base raw storage `16,794,614,880 B` (excluding separate 26ch bridge fits/predictions), although the frozen P6-B1 protocol scope includes the historical 26ch bridge. `P6B0_RESOURCE_PLAN.md` text contains bridge-inclusive counts/explanation, but the machine-readable authorization/receipt projection is incomplete/inconsistent if used alone. The 20,736/34,992/475,632 bridge-inclusive arithmetic above is verified correct and must be substituted in a new versioned P6-B1 planning config or P6-B0-A amendment before authorization; P6-B0 itself is preserved unchanged.

## 3. Readout/statistical implementation audit

### 3.1 Fold-local scaling/PCA and alpha selection

- P5 historical `prepare_svd` fits feature mean/scale on the exact fitting partition only (`x.std(axis=0)` population ddof0; zero-variance scale=1), computes target mean and centered target projection; `arm_a_inner_selection` fits inner scaler/state per inner fold only, uses inner-fit target variance for validation normalized MSE, selects minimum mean curve with lowest-α exact tie; outer refit uses outer fitting partition only. P6-B0 SAP/config match this training-only scope, including PCA fold-local inner/outer fitting and exact lowest-α tie wording (historical P5 metadata "stronger regularization" wording was already prospectively corrected in P6-A0/B0; P5 code text remains historical untouched).
- P6-B0 `p6b0_reference.ridge_fit_standardized` matches sklearn StandardScaler+Ridge(solver="svd",fit_intercept=True) on synthetic tests; `pca_fit_standardized` fits only training rows, caps rank at `min(n−1,d)`, and validation perturbation does not change fitted state. B360 inner-fit row floor is `2B/3=240` → centered PCA rank cap `239`; both prespecified ranks `64/128` are feasible.
- **Finding (execution-readiness gap, not P6-B0 defect):** no production P6-B1 cache extractor/validator, allocation/nested-CV fit driver, or full independent replay implementation exists yet in the repository; P6-B0 provides only protocol/reference utilities. P6-B1 authorization must require implementation + fresh readiness receipts + the smoke gate in §6 before full execution.

### 3.2 Common-reference denominator isolation

- P6-B0 formulas define `Var_{u,k}` from all scans of the nine outer-fit participants' full 501-frame targets per fold, evaluator-only, same for every condition/arm/family; P6-B0 tests verify `scan_metrics` formula and no-self-normalization (`2×` reference variance halves NMSE exactly). Synthetic profiling confirms changing `Var` scales metric inversely (`ratio=1000.0000000000001` for 1000× variance; max error `1.14e-13`) while fit parameters/selected α/predictions are unaffected because reference variance is never passed to fitting/selection.
- P6-B1 implementation must enforce this in code: reference variance must be computed once per fold and passed only to scoring; invariance test (counterfactually perturbing reference variance leaves fits/selected α/predictions/PCA unchanged) is required in smoke/replay gate. No code evidence of leakage exists in P6-B0 because no real fit is executed.

### 3.3 SVD reuse across alpha candidates and numerical parity

- Historical P5 `prepare_svd` computes one SVD state per fitting partition, and `ridge_coefficients`/`predict_from_params` reuse that SVD state across all 11 α candidates (per inner fold and outer refit). Thus the P6-B0 phrase “Ridge solves or equivalent” must **not** be interpreted as 404,784/475,632 independent SVD decompositions; at runtime a partition SVD produces coefficients/predictions for all 13 α candidates by multiplying precomputed `projection=U^T(Y−Ymean)` by `s/(s²+α_actual)`.
- Synthetic parity against independent `StandardScaler + sklearn Ridge(solver="svd", fit_intercept=True)` across representative shapes:

| Synthetic case (n rows × d features) | SVD-reuse path CPU time | Max prediction diff vs sklearn | Max coefficient diff vs sklearn | Historical uncentered SVD style max prediction diff vs sklearn |
|---|---:|---:|---:|---:|
| 240 × 1924 (B360 inner × C2 26ch wide) | 0.0750 s | 0.0 | 0.0 | 5.27e-15 |
| 720 × 1140 (B720 outer × C2) | 0.3408 s | 0.0 | 0.0 | 1.05e-14 |
| 1440 × 1536 (B1440 outer × M1) | 1.7044 s | 0.0 | 0.0 | 1.04e-14 |
| 720 × 256 (B720 outer × M2) | 0.0343 s | 0.0 | 0.0 | 4.44e-15 |
| 1440 × 1140 (B1440 outer × C2 with PCA128 case) | 0.9965 s | 0.0 | 0.0 | 1.07e-14 |

- **Historical centering convention reconciliation:** P5 `prepare_svd` omits an explicit second centering of standardized X and sets intercept `target_mean`; sklearn `Ridge(fit_intercept=True)` centers standardized X internally and intercept is `Ymean−Xmean@coef`. On synthetic cases the P5 historical uncentered convention differs from sklearn by ≤`1.07e-14` in predictions (coef/intercept differences ~3e-16), because standardized column means are zero to floating precision. P6-B0 reference explicitly centers and matches sklearn exactly; this is a harmless numerical convention difference, but P6-B1 independent replay tolerances must cover it (proposed ≤1e-5 predictions/1e-6 coef/1e-8 intercept).
- **PCA parity:** sklearn `PCA(n_components=128,svd_solver="full")` on 1440×1140 took `0.953 s` wall (`0.945 s` CPU); explained-variance ratio max abs diff vs independent SVD `8.67e-19`, total explained variance `0.314446087`. PCA fit cost is comparable to a feature-matrix SVD and is not counted as a cheap α solve; our runtime estimate accounts for two PCA ranks × full SVD paths approximately.

### 3.4 Fixed effective-df numerical stability

- P6-B0 reference `solve_alpha_for_target_df` (300-step bisection) and historical P5 `solve_alpha_actual_for_df` (doubling bracket + 300 steps) were tested on synthetic rank-deficient, collinear, zero-variance, high-condition (`κ` up to ~8.6e15) designs and an extreme singular-spectrum stress case `logspace(8,−16,200)` for targets `rho×n_fit` (including 1e-6): max achieved relative target error `3.70e-16`, alpha relative difference vs independent doubling bracket `0.0`, all finite positive α. Targets outside `(0,rank)` fail closed. No numerical stability defect found for P6-B0 standardized feature regime; P6-B1 must still assert target feasibility and tolerance per Arm C.

### 3.5 Allocation and representation identity

- Audited P6-B0 manifest/config unchanged; allocations432, inner sets100, 20,736 bridge-inclusive outer fits use identical allocation/inner IDs across all six19ch families, four-family26ch bridge and all arms. C2 bridge dimension1924 is present in representation contracts/config; M1/M2 excluded from bridge. Public manifest anonymized slot ranks only; no participant/scan identifiers.
- **Finding (minor source arithmetic in P6B0_RESOURCE_PLAN):** the bridge incremental fit-artifact estimate used the primary-family average artifact size (`462,256 B`) although bridge dims are `520/1924/800/800` (average d=1011) and historical artifact arrays scale with d and min(B,d). Recalculating with historical array formula `(2d+d×64+64+min(B,d))×8 B +12,000 B metadata` gives bridge fit artifacts `1,905,776,640 B`, **308,219,904 B above** the resource-plan estimate `1,597,556,736 B`; base matrix refined fit storage is `7,915,221,504 B` (vs P6-B0 style recomputation `8,167,882,752 B` / stated `8,167,875,840 B`); refined bridge-inclusive raw total is **20,109,934,944 B** (`20.11 GB`) vs P6-B0 stated `20,054,369,376 B` (difference `+55,565,568 B`, `+0.0556 GB`). Proposed 40 GB cap still has `19.89 GB` headroom; no cap violation, but the bridge-inclusive planning table/config must be corrected in the amendment.

## 4. Cache completeness, precision and independent replay readiness

- **Cache completeness:** P6-A1 qualification produced only bounded 3-slot qualification features/receipts (not full 15-scan P6-B1 caches). Historical private training-role metadata confirms 15 scans with aligned shapes `(567,520/800)` etc, but P6-B1 requires fresh 19ch ordered+global caches for all six families and 26ch bridge caches for C1/C2/F1/F2; no full P6-B1 cache or cache-manifest schema is present today. This is expected at planning stage but is an execution-readiness condition: P6-B1 must implement/validate per-scan shape/dtype/finite/dimension/channel/support/source/checkpoint/precision hashes and reject incomplete/unauthorized caches before extraction/fitting.
- **Precision:** P6-B0 carries P6-A1 contracts: C1/C2 float64 compute→float32 store; F1 CBraMod CUDA autocast fp16 batch16 pooled float32; F2 LaBraM CUDA autocast fp16 batch8 pooled float32 (v3 tolerances); M1 UBM official Ampere bf16 varlen-attention path pinned; M2 Brain-OF deterministic float32 contract. Readout uses float64 after deterministic cache cast. P6-B1 smoke must verify per-family repeat determinism and parity tolerances from P6-A1 before full extraction; no silent precision switch.
- **Independent replay requirement:** P6-B0 config/plan states separate independent verifier, refits/replays allocations/selection/predictions/metrics, but does not yet specify numeric replay tolerances/smoke gate. Proposed predeclared gate below (§6) supplies explicit tolerances and stop conditions for P6-B1 authorization; P6-B0 remains unchanged.

## 5. CPU, memory, storage and I/O estimates (bounded synthetic profile)

- **Profile-derived fitting CPU:** using SVD-reuse path CPU coefficient from five representative shapes (`6.10e-10 CPU-s` per `n·d·min(n,d)` operation) and partition-level SVD counts (4 partitions/config for ArmA extended/global/PCA/bridge, not per-alpha refits):
  - primary ordered SVD paths ≈`2,282.6 CPU-s`; global ≈`437.9 CPU-s`; PCA controls (two ranks) ≈`4,565.2 CPU-s`; bridge ≈`1,936.0 CPU-s`; **total fit SVD path CPU ≈`9,221.8 CPU-s = 2.56 CPU-hours`** (single-node synthetic NumPy profile; no I/O/extraction/replay/failed attempts).
  - Conservative P6-B1 total estimate `≈6.84 CPU-hours` (fit paths×1.5 +3h margin for extraction/QA/independent replay/I/O/failures), far below proposed **24 core-hour** cap; historical P5 Stage A anchor (`0.2289` allocated core-h for768 fits/1,152 inner) is consistent with efficient SVD reuse. This should be re-profiled by the real-data smoke gate; P6-B0's earlier per-solve multiplication should not be used as a literal SVD count.
- **Memory:** synthetic audit peak RSS `344 MB`; largest representative matrices (1440×1536 float64 ~17.7 MB, SVD workspace/coefficients ~tens MB), feature caches per scan small; full P6-B1 single-worker memory expected <1–2 GB, comfortably within host/GPU job resources. No GPU memory implication for readout; P6-A1 GPU qualification peaks remain <1 GB (F1/F2 <150 MB, M1 ~603 MB, M2 ~384 MB).
- **Storage:** verified cache raw total `315,750,240 B` (19ch194,187,600 +26ch121,562,640); base predictions float32 `8,310,988,800 B`; bridge predictions `1,662,197,760 B`; base fit artifacts refined `7,915,221,504 B`; bridge fit artifacts refined `1,905,776,640 B`; **refined bridge-inclusive raw total `20,109,934,944 B` (~20.11 GB)**, plus metadata/temporary/failed/verification margin; proposed40GB cap leaves ~19.89GB raw headroom, sufficient with conservative margin (~25–50%) though actual storage should be measured in smoke. If P6-D calibration intervention is removed (see calibration audit), remove its `18,862,080 B` calibration cache and 1,152 calibration-regime fits; proposed P6-D 10GB cap remains ample and conservative.
- **I/O:** dominant I/O is 15-scan feature-cache reads and NPZ artifact/prediction writes; prediction archives per condition ~1.9 MB float32 across folds, 4,320+864 conditions; sequential/streamed per fit avoids loading all artifacts. Smoke gate must measure actual I/O/elapsed; no hidden cache duplication / native-token storage allowed.

## 6. Proposed predeclared real-data extraction/runtime smoke gate for P6-B1 (NOT EXECUTED)

Before any full P6-B1 extraction/fitting/scoring, a separately authorized P6-B1 must pass a fresh smoke gate on **only the authorized 15 training-role scans** (no development/exposed-test, no target decode in extraction smoke, fresh task-local private namespace, fresh code/config/resource/role receipts binding exact hashes; all failed attempts counted):

1. **Extraction smoke:** extract/verify all six 19ch primary+supporting families and 26ch bridge C1/C2/F1/F2 on a predeclared small subset — at minimum **one predeclared training-role scan** for all families, plus a second scan on F1/F2/M1/M2 if needed to verify cross-scan/loader identity. Require exact channel/order/support/shape/finite/dtype/dimension checks, source/checkpoint hashes, no target reads, deterministic repeat within P6-A1 per-family tolerances (C1/C2 exact/repeat parity; F1/F2 autocast repeat within predeclared tolerances; M1/M2 repeat `1e-6/1e-5` etc.), and successful wrong-role/unauthorized-scan rejection. Record elapsed/CPU/GPU peak memory/bytes; extrapolate 15-scan extraction/runtime/storage and **stop** if projected beyond approved caps or if any fidelity/role check fails. No full-cohort extraction before this gate passes and is independently verified.
2. **Readout smoke:** on one predeclared fold/draw/budget/N allocation for all six 19ch families plus bridge families (real authorized training-role features/targets, no held-out discovery outcome claims), implement/compare:
   - single-SVD α path vs independent sklearn `StandardScaler+Ridge(solver="svd",fit_intercept=True)` for all13 α candidates: scaler mean/scale max abs `≤1e-10`; coefficients `≤1e-6`; intercept `≤1e-8`; predictions max abs and rel `≤1e-5`; selection curves `≤1e-6`; selected α exact; achieved df `≤1e-8`; Arm C target df rel `≤1e-6`; α normalized rel `≤1e-7`.
   - inner 3-fold participant-disjoint partitions, `2B/3`/`B/3` frame budgets, outer refit on exact allocated frames; PCA ranks64/128 inner/outer train-only with validation/test perturbation invariance, explained-variance ratio/transform/predictions parity (`≤1e-10` ratio, `≤1e-5` predictions), rank-cap fail-closed; median/PCA result checks.
   - common-reference subtraction: reference variance computed once per fold from9 outer-fit participants/scans full501 support, never passed into fitting/selection; perturbing it counterfactually must leave fits/selected α/df/PCA/predictions bitwise/exact unchanged (tolerance ≤1e-12 for floating serialization) while scaling NMSE metric inversely; failure stops.
   - allocation/representation identity: exact432/100 manifest IDs, identical allocated rows/inner partitions across families/reps; missing/duplicate/nonfinite/out-of-support rows fail closed.
   - CPU/memory/storage/I/O profile at representative cases and allocation(s); project full bridge-inclusive20,736/34,992/475,632 matrix and extraction; require fresh projected CPU/GPU/storage within approved caps with conservative margin; otherwise stop/request new authorization.
3. **Independent verification of smoke and full run:** separate verifier refits/replays all selected α/PCA/predictions/metrics, checks source/feature/target/role→prediction isolation, hashes, resource ledger, public safety and report consistency. Full P6-B1 scientific analysis may start only after smoke PASS, fresh readiness receipt and explicit authorization; no outcome-dependent tuning from smoke.

## 7. Audit conclusion

- Bridge-inclusive matrix arithmetic **verified**: `20,736` outer fits, `34,992` inner partitions, `475,632` Ridge solves/equivalent; SVD reuse is computationally feasible and should be implemented/replayed, with profile fit CPU ~2.56 h (`~6.84 h` conservative estimate) and refined raw storage `20.11 GB` well under proposed40 GB cap.
- **Defects/gaps requiring prospective amendment/authorization conditions:** (i) P6-B0 machine-readable config resource projection omits bridge counts/raw storage; (ii) resource-plan bridge fit-artifact storage underestimated by `308,219,904 B` (net bridge-inclusive raw `+55,565,568 B` after base refinement), though caps remain sufficient; (iii) P6-B0 has no concrete real-data smoke gate/numeric replay tolerances or production P6-B1 extractor/fitter/cache validator yet; (iv) P6-B0 SAP typo/unclear “three random seeds?” should be corrected editorially in amendment; (v) statistical and calibration amendments in companion audits are required before P6-B1.
- **No real data/extraction/fitting executed in P6-B0-R; STOP after review; decision `AMENDMENT_REQUIRED`.**

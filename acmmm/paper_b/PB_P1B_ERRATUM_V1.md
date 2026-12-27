# PB-P1B Erratum v1 — Versioned Defect Record and Affected-Artifact Inventory

**Status:** `FROZEN_OUTPUTS_PRESERVED_MATERIAL_DEFECTS_REPORTED_AWAITING_DECISION`

- Frozen protocol SHA-256: `dc8dd664bb9066242fb10dcdbe235fb88f5858a2540894214297bfc615f47bdf`; frozen protocol freeze commit: `d4e626d00dee95c37965a06e872206300bddc512`; pre-PB-P1B base: `34a9aa381aa28b67f420b7ecff0ea5be15565664`.
- All 1000 private system files and frozen scoring summaries are preserved unchanged. Original v1 public JSON/CSV hashes are preserved privately (`PB_P1B_RESULTS.json` v1 SHA-256 `229ecc276cfeca7f85745a292cddb8ddc3270134d4984d982485ceee90835188`; CSV v1 SHA-256 `aea7f9ea4342807c65e1108dc84c4b2a20a554a58d4ddcc95dae7bde2f4d9b86`). The only public-results regeneration populated previously-None DSA convergence summary reporting fields from frozen private records; all score/paired/lambda fields and CSV bytes are unchanged. No corrected full-grid scoring was performed.

## Defect 1 — Condition-10 finite-T permutation population (frozen outputs preserved)

Frozen protocol fixed `B_h=0` for `h>0` under condition 10 within-trajectory uniform temporal permutation. For finite `T=128`, permutation averages over ordered distinct time pairs and retains nonzero covariance:

`Gamma_perm = Σ_{k=1}^{T-1} (T-k)(Gamma_k + Gamma_k^T) / (T(T-1))`.

For diagonal AR-mixture latent dynamics, `b_perm` has min/max `0.015550` / `0.126674` (strictly positive; direct ordered-pair check max error `0.000`). With observation noise variance `σ²`, frozen per-feature unpaired standardization `D=diag(1/s_m)`, and square orthogonal observation `O`, the corrected standardized population predictor is:

`A_h^{pop,corr} = (1/(1+σ²)) D O Gamma_perm O^T D^{-1}` for every `h∈{1,2,4,8}`.

Frozen condition-10 diagnostics reflect the defect: all frozen public `operator_commutator_residual_population` means are zero (`True`), and `32/32` relative population-error entries are `None`. On representative frozen system `(seed42, draw0, m4)`, frozen J is anchor-only ridge (rank `64`, Recall@1 `0.039062`), while corrected J has Recall@1 `0.141602`, rank `256`, and nonzero arm population residual `0.00089486`.

**Affected artifacts:** condition `10_ar_temporal_permutation` only; 100 system files, 200 system-m cells. Arm J: all W-dependent metrics and identification diagnostics. All arms A–L: `operator_commutator_residual_population`; all `operator_estimation_errors` artifacts (32 absolute + 32 relative = 64 keys/system); affected public summaries, CSV/paired-difference fields for those metrics. Observed-data metrics of A–I/K/L other than population diagnostics are unaffected. DSA controls and lambda grid are not run on condition 10 (unaffected).

**H interpretation:** In condition 10, unpaired trajectories are already permuted; method H applies an independent permutation, whose composition with a uniform permutation is again uniform. H therefore estimates the same nonzero `Gamma_perm` as G in expectation under condition 10; it is not a zero-temporal-covariance control there.

**Minimal correction cost (not executed):** approximately `0.09` CPU core-hours (condition-10 100 systems ×2 m regenerate/preprocess/refit and re-aggregate/check affected condition-10 fields only).

## Defect 2 — SOBI-style method L inverse whitening and whitenened anchor signs

Frozen implementation computed `W_frozen = Vy_m diag(signs_raw) Vx^T`, omitting `P_x`, `P_y^{-1}` and using unwhitened anchors for signs. Correct convention is:

`W = P_y^{-1} V_y Pi^T S V_x^T P_x`, with `P_x=C0_x^{-1/2}`, `P_y=C0_y^{-1/2}`, pairing `Pi` from minimum-cost lag-signature assignment, and signs from whitened diagonal anchor coordinates `V_x^T P_x Xa` vs `Vy_m^T P_y Ya`.

**Exact synthetic nonidentity-whitening test:** frozen `max|W-W_true|=15.74` and eval relative error `1.708`; corrected `max|W-W_true|=4.009e-09` and eval relative error `1.49e-10`; diagonal-coordinate identity error `4.818e-14` (all float64; tolerance `atol=1e-8, rtol=1e-6`).

**Profile-seed (non-scoring) impact and cost:** W differs by up to `0.499` relative in m=4 across conditions; sign flips occur in condition 9 (`1`). **Affected arm: L only**, all 10 conditions and all m (2600 system-m cells / 1000 systems). Affected L metrics: `recall_at_1`, `recall_at_5`, `mrr`, `shared_reconstruction_error`, `anchor_residual_mse`, `operator_commutator_residual_arm`, `operator_commutator_residual_population`; paired G−L differences for those metrics. L identification K0 diagnostics, assignment cost, sweeps, orthogonality error, wall time and peak bytes are independent of W and unaffected.

**Minimal correction cost (not executed):** measured straightforward L-only rerun on all 1000 systems/all settings projects `1.1381` CPU core-hours (preprocess `0.0673` + L-only `1.0708`), plus re-aggregation/check; well below the 40 core-hour cumulative cap. No other arm needs rescoring for this defect.

**Unresolved numerical qualification:** SOBI-style Jacobi hit the 100-sweep limit on `153` system-m entries (`75` unique systems) by condition `{'2_ar_mixture_primary': 5, '4_ar_noise03': 8, '5_ar_unpaired16': 16, '7_ar_repeated_delta025': 38, '8_ar_private8': 22, '9_ar_y_delta_permuted': 4, '10_ar_temporal_permutation': 60}`; orthogonality error max `5.274e-14`; frozen metrics preserved; report as nonconvergence qualification.

## Other implementation/reporting/verification findings (non-scoring or fixed reporting)

- **Checker nested-key bugs:** independent checker had missing selected→steps/loss/grad/orth key mapping in DSA aggregation and DSA replay used an independent optimizer path that on one condition1 m16 delay_block restart exceeded the frozen iterative tolerance under cross-node floating variability (failed job 15539591 preserved). Corrected checker key mapping and independent numpy analytic replay; failed receipts/logs preserved; no tolerance relaxation.
- **Aggregation convergence-summary key bug:** v1 public results had `None` for selected DSA convergence summary scalar fields because aggregator used `selected_*` keys against the selected record's actual keys; fixed in `aggregate_pbp1b.py` and re-aggregated from frozen private files: exactly 144 DSA convergence summary fields populated, no scores/paired/lambda fields changed, CSV byte-identical; frozen v1 copies and hashes preserved privately. Public results now report DSA steps/loss/grad/orth/det/init summaries.
- **JSON boolean serialization:** `clean_json_obj` checked int before bool (bool is subclass), storing booleans as 0/1 in frozen private outputs; fixed ordering after audit; numeric semantics unchanged and frozen files were not rewritten.
- **Verification attempt 2 failure (job 15539676):** TypeError on None convergence summary fields exposed the aggregation bug above; preserved; final frozen verifier retry 15539699 tracked in ledger.

## Combined disposition

- Exact affected arms: **L** (all conditions/m; corrected SOBI W/signs/inverse whitening); **condition-10 J and condition-10 population diagnostics across arms** (see inventory above).
- Combined minimal correction cost estimate: `1.2281` CPU core-hours; no corrected rescoring performed pending explicit authorization.
- Frozen failures preserved and counted: profile `15538646`, aggregation `15539022`, `15539034`, verification attempts `15539591`, `15539676`; aggregation success `15539284`; full grid `15538744` (50/50 complete); audit/verification successes `15539520`, `15539699`; all jobs recorded in manifest/ledger/accounting.
- Independent implementation audit receipt: `VERIFIED` (7/7); independent frozen verifier receipt: `VERIFIED` (24/24)


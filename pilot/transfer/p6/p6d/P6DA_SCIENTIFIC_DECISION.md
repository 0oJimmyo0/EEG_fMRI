# P6-D-A — Scientific Decision (Descriptive Synthesis Only)

Created `2026-12-21T06:27:24Z`. Config SHA-256 `ffae21913da637da48822d0f45faf3dc9c1819b22f17b94f7e6f492c9247706b`; freeze SHA-256 `c6773f6c89345dce568c6c4963aa4e7023e28ff31ec45abf06c7260a4d482a63`. Independent replay PASS; smoke qualification PASS. **Decision label: `DESCRIPTIVE_MECHANISTIC_AND_SENSITIVITY_SYNTHESIS_ONLY_NO_CONFIRMATORY_CAUSAL_EXTERNAL_CLAIM`. STOP after P6-D; P7 NOT AUTHORIZED.**

## 1. What was executed and what is verified

- Task 1: complete prespecified geometry/readout diagnostics on verified P6-B1/P6-C discovery-cohort caches/artifacts (six primary representations and ten available architecture-matched random encoders); all outputs independently recomputed by complete replay.

- Task 2: amended 4,320 scan-specific transductive Ridge models + 192 allocation-specific UBM alternative-scaler outer Ridge models, each with sealed target-free predictions, independent sklearn/own-math refit parity, independent complete scoring and independent Task-1 verification; both regimes are explicitly non-deployable sensitivities; official P6-B1/P6-C baselines and historical artifacts remain untouched.

- Task 3: this bounded descriptive synthesis integrates geometry, readout, decomposition, normality/access sensitivity, random-control context and all negative/contradictory findings. No confirmatory test, p-value/FWER gate, causal mediation, external validation or post-hoc rescue is claimed.

## 2. Absolute performance and G/I findings together

- Across existing P6-B1 primary Arm A/H/C and P6-C random-control groups, all absolute metrics/decompositions are reported in `P6DA_GEOMETRY_RESULTS.json` and condition tables; all 28 Task-2 condition groups and 13 metrics are in `P6DA_INTERVENTION_RESULTS.json`. Primary interaction mean range across reported family×arm×budget cells: `[-0.069482, -0.0023405]`, mean `-0.03629`, negative mean count `30/30`; random-encoder interaction mean range `[-0.070251, -0.021373]`, mean `-0.041091`, negative `40/40`.

- `G = NMSE(N3) − NMSE(N9)` and `I = G_target − G_C1` are joint allocation-contrast quantities, not absolute prediction quality; absolute NMSE/r/R²/decomposition terms are reported alongside every G/I value, including conditions where representation-family differences in absolute performance contrast with interaction signs. Sign convention remains negative I = smaller diversity effect relative to C1 (not necessarily better absolute prediction).

## 3. Geometry, redundancy and readout associations (descriptive)

- Fit-geometry participation ratio means span `[3.0386, 146.07]` and entropy effective-rank means span `[8.1163, 261.38]` across the 16 representations; standardization changes spectra/participation ratios (raw PR mean `47.59` vs standardized `54.313`). Achieved-df/α boundary saturation and near-tie diagnostics are reported per representation/arm/budget/N/draw without treating boundaries as automatic invalidity or retuning α.

- These geometry/α/df/ESS/covariance relations are cross-condition descriptive associations only; no identified mechanism or causal mediation is claimed.

## 4. Conventional, random and pretrained representation context

- Conventional C1/C2 geometry and interactions, all ten random CBraMod/LaBraM-seed interactions, and pretrained F1/F2 interactions are reported in full. F1 CBraMod pretraining-specific benefit is **not established** by this design: F1_ordered is a bundled family pipeline, available random seeds show the random-control interaction range above, and P6-C bounded random-control findings are preserved without seed selection or n-inflation. No M1/M2 pretraining-specific claim is made.

- **Metric orientation audit (not a false disagreement claim):** NMSE/raw MSE and error-decomposition terms are lower-is-better; Pearson r and R² are higher-is-better, so their error-oriented interaction is −I. Across the 30 primary family×arm×budget cells and 40 random-encoder×arm×budget cells, I_NMSE<0 in `30/30` and `40/40` cells, and raw-MSE I has the same sign as NMSE I in `30/30` primary cells. After orientation, R² agrees in `30/30` primary and `40/40` random cells; Pearson r agrees in `29/30` primary and `40/40` random cells. Genuine oriented disagreements are listed explicitly in the replay receipt (`[{"cell": "M1|C|B720", "pair": ["common_reference_nmse", "pearson_r"], "values": [-0.0023405416051670014, -0.0016797667132862175]}]`), rather than mislabelling expected opposite raw signs of lower-is-better and higher-is-better metrics as contradiction. LaBraM F2’s negative I_NMSE together with positive I_R²/I_Pearson r is therefore orientation-consistent, while its decomposition components and absolute magnitudes still differ by family and condition; no single metric rescues another.

## 5. Transductive normalization sensitivity (A1; non-deployable)

- Across the 24 transductive condition groups, NMSE change vs matched P6-B1 Arm A baseline spans `[-6.3989e-05, 0.021248]` (mean `0.0079213`, negative `1/24`). Transductive interactions versus within-regime C1 reference and cross-reference sensitivity are sensitivity diagnostics, not deployable normalization claims: effects are heterogeneous across representations/conditions, sign flips occur (per-cell participant sign-flip counts `[1, 0, 0, 1, 1, 1, 1, 0, 0, 2]`), and no uniform direction or causality is claimed.

- **C1 reference sensitivity:** C1 itself changes under transductive normalization; `delta_G_ref_C1` absolute means per family/budget reach up to `0.01036`. Thus interaction changes partly reflect the normalization-dependent reference as well as target representation; both within-regime and cross-reference (transductive target vs baseline C1) contrasts are reported explicitly and neither is cherry-picked.

## 6. UBM alternative-scaler sensitivity (A2; non-primary, non-deployable)

- UBM alternative-scaler NMSE change vs matched P6-B1 Arm A M1_ordered baseline spans `[0.00032647, 0.0011379]` across budget/N conditions (mean `0.00073203`). M1 interaction I means are baseline `[-0.0418935526684778, -0.016560827358756008]` vs alternative `[-0.04132977808091657, -0.01712402318903397]` by budget (delta `[0.0005637745875612296, -0.0005631958302779646]`), with C1 fixed at verified P6-B1 Arm A; sign changes/mixed direction are reported without rescue. This training-only allocation-scaler sensitivity is not a replacement for official full-record UBM preprocessing and does not establish deployability or causal preprocessing effects.

## 7. Weak-prediction behavior and contradictions/negative findings

- Constant-prediction ROI counts across Task-2 condition groups are low on average (`0` per scan ROI mean) but weak Pearson (`|r|<0.05`) ROI counts average `9.1777` across 64 ROIs, confirming weak/mixed prediction behavior in many conditions; decomposition terms and zero-variance/constant rules are reported explicitly and are not hidden by correlation-only summaries. All contradictory sign/magnitude patterns across representations, arms, budgets, universes, draws, random seeds and normalization regimes are preserved in the public results JSON without exclusion or favorable selection.

## 8. Claim boundaries and progression

- Evidence is restricted to the existing 12-participant/15-training-role-scan NeuroBOLT discovery cohort; development data remain CLOSED; former locked-test participants/eight scans are EXPOSED/unavailable and are not independent confirmation or fresh data; ACM MM is isolated. F3/F4 remain blocked; UBM Track-B/Brain-OF limitations and P7-A1a `TECHNICAL_NO_GO` are preserved.

- No confirmatory/FWER, causal, external-validation, deployability or pretraining-specific claim is made. External replication is proposed separately only (not executed/not authorized). Science stops at P6-D synthesis; **P7 remains NOT AUTHORIZED**.

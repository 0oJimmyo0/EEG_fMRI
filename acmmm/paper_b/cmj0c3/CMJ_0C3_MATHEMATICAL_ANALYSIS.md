# CMJ-0C3-P Mathematical Analysis — Pairwise Residual Graph Identifiability, Block-Sparse Attribution and Conditioning

**Stage:** CMJ-0C3-P (preparation only)
**Status:** `PREPARATION_ONLY_AWAITING_RESEARCHER_APPROVAL`
**Companion evidence:** `CMJ_0C3_HISTORICAL_AUDIT.json` (existing-conditioning diagnostics), `CMJ_0C3_PROTOCOL_PROPOSAL.md` and `CMJ_0C3_GAP_REPORT.md`

## 1. Setup and notation

Let the four modalities be indexed by `m ∈ {1,2,3,4} = {EEG, EOG, EMG, ECG}`. For an epoch `t`, the frozen CMJ-0B branch encoder for modality `m` maps a normalized signal `x_m(t) ∈ R^{C_m × 3000}` to a clean latent embedding `z_m(t) ∈ R^d`, `d = 128` (`C_m = 4,2,1,1`). Let `z(t) ∈ R^{4d}` denote the stacked clean embedding. All computations in CMJ-0C3-E are source-only fit/select/calibrate roles plus frozen validation scoring; no encoder parameter is updated.

An embedding-level corruption of modality `m` produces `z'_m(t) = E_m(T_m x_m(t)) = z_m(t) + δ_m(t)` plus possibly nonlinear higher-order terms. The **additive fault model** `z'_m = z_m + δ_m` is a local approximation used below for identifiability analysis; it is exact only in the linearized sense and can fail for large corruptions because `E_m` is a convolutional network. A necessary condition for any embedding-based detector is that the corruption changes the embedding: `δ_m ≠ 0` (or the embedding distribution changes). Some signal corruptions (e.g., small temporal shifts) may be almost invariant under the encoder, making them intrinsically hard irrespective of residual method.

### 1.1 Existing CMJ-0C2 residuals and scores

- **3-to-1 predictor (`C1`):** for target `m`, `f_m: R^{3d} -> R^d` predicts `z_m` from `z_{-m}` (concatenation of the other three modalities). Residual `r_m = z_m - f_m(z_{-m}) ∈ R^d`.
- **Clean calibration:** on calibrate-role source participants, per-dimension residual mean `μ_m` and population std `σ_m` are estimated; standardized score `s_m = sqrt(mean_j ((r_{m,j} - μ_{m,j})/(σ_{m,j}+ε))^2)` (equivalently RMS of diagonal-standardized residuals). Calibrate-role clean scores define a threshold; CMJ-0C2 used the 99th percentile, and intervention triggers if `max_m s_m / threshold_m > 1` strictly, selecting the arg-max modality. Detection score `D = max_m s_m/threshold_m`.
- **Predicted-latent ridge reconstruction:** given the other three modalities, target `m` is replaced in the fused logits by the ridge-predicted latent `f_m(z_{-m})`; if no policy triggers, Source-Only logits are used. Recovery is evaluated after swapping in the reconstructed latent for the predicted modality, not by changing the encoder.

### 1.2 Proposed pairwise graph (`C2`) and joint attribution (`C3`)

- **Directed pairwise edges:** train `f_{i←j}: R^d -> R^d` for every ordered pair `i ≠ j` (12 directed edges) using the fit role, select regularization on the select role, calibrate residuals on the calibrate role. Residual vector `r_{i←j} = z_i - f_{i←j}(z_j)`.
- **Affine dictionary:** because the primary family is ridge, write `f_{i←j}(z_j) = A_{i←j} z_j + c_{i←j}` after absorbing standardization. (Affine form is exact for ridge in raw coordinates.) Let `r ∈ R^{12d}` stack all 12 directed edge residuals.
- **Fault dictionary:** for an additive perturbation `δ_k` on modality `k`, the noiseless change in `r` is

  `D_k δ_k = [ blocks: (k←j) block = +δ_k for j≠k;  (i←k) block = -A_{i←k} δ_k for i≠k;  other blocks = 0 ]`.

  Stacking the four candidate blocks gives the **joint fault dictionary** `D = [D_1 D_2 D_3 D_4]` and model `r ≈ r_clean + D a`, where `a = [δ_1;δ_2;δ_3;δ_4] ∈ R^{4d}` is block-sparse when few modalities are corrupted. This dictionary is analytic from the frozen ridge weights and uses **no synthetic corruption supervision**.

- **Structured attribution (`C3`):** solve a block-sparse inverse problem

  `â = argmin_a 0.5 || W^{1/2}(r - D a) ||_2^2 + λ Σ_k || a_k ||_{2}`

  where `W` is a calibration residual precision/whitening estimate (diagonal or shrinkage covariance; unresolved `ATTR-SOLVE-01`) and `a_k ∈ R^d` is the `k`-th modality block. Candidate modality score can be block L2 norm/penalized contribution; detection threshold is set from source-calibrate clean residuals to a target false-positive rate; attribution is the arg-max block among active/triggered candidates. Single-fault primary is assumed for localization; multi-fault diagnostics remain exploratory.

## 2. Pairwise residual graph identifiability

### 2.1 Exact common-mode counterexample for difference-consistency graphs

Consider the ideal homogeneous consistency predictor `f_{i←j}(z_j) = z_j` for every ordered pair (or any pair of modalities with a common offset that cancels). Then `r_{i←j} = z_i - z_j`, and for any common vector `c ∈ R^d` applied to all four modalities `z_m -> z_m + c`, every residual is unchanged:

`r'_{i←j} = (z_i + c) - (z_j + c) = z_i - z_j = r_{i←j}`.

Thus **any common-mode corruption across all modalities is completely unobservable** by pairwise differences, even though every individual modality changed. The stacked edge map has, for each coordinate, the incidence matrix of a connected 4-node directed graph; its rank is `4 - 1 = 3`, and its null space is spanned by the all-ones node vector. Therefore `rank(D) ≤ 3d < 4d = 4·128`: the four `d`-dimensional fault blocks are linearly dependent, with relation `Σ_k D_k δ = 0` for every `δ ∈ R^d` (under identity difference predictors). This is a structural gauge freedom, not a finite-sample artifact.

**What remains identifiable under the common-mode null space:** under an explicit **at-most-one-fault** prior, a single-node perturbation `δ` produces a distinct signed star signature on incident edges; for a connected graph with at least three nodes, the columns `D_k` for different `k` are not collinear as block maps, so one can identify which node is the single source in noiseless, correctly-specified conditions if the graph is connected and the single-fault support is privileged. However:
- Multi-fault attribution is non-unique: the single-node fault `k` is observationally equivalent to simultaneous opposite-sign faults `-δ` on all other nodes (`D_k δ = -Σ_{l≠k} D_l δ`), and adding any common-mode vector to all blocks leaves `D a` unchanged.
- With noise, finite samples and group-sparse regularization, the null-space/small-singular directions can split mass across blocks or choose a sparse alternative; support recovery is not guaranteed by connectivity.
- In practice, pairwise predictors are **not** identical differences: `A_{i←k}` are different 128×128 matrices learned for each target/donor pair. Asymmetry can numerically remove the exact common-mode nullspace (`D` may have rank 4d generically), but then the near-null space is governed by how close the predictors are to common conditional expectation maps. The exact identity case proves that graph consistency alone has no structural rank guarantee; the asymmetric case requires an explicit rank/singular-value/conditioning audit of the realized `D`, which must be reported.

### 2.2 Predictor null spaces and weak cross-modal coupling

Even when `D` is formally full rank, a modality's corruption may be weakly observable if its embedding changes mostly in directions that do not couple to the other modalities or that predictors ignore. Two distinct mechanisms must be separated:

1. **Encoder invisibility:** if `E_k(T_k x_k) ≈ E_k(x_k)` (e.g., small time shifts/permutations nearly averaged out by convolution/pooling), then `δ_k ≈ 0`; no residual method can detect it from embeddings. This is an encoder-sensitivity limit, not a fault-isolation flaw.
2. **Predictor/transfer insensitivity:** for edge `i←k`, the clean-target residual changes by `-A_{i←k} δ_k`. If `δ_k` is in or near the left null space of `A_{i←k}`, corruption does not propagate to that edge. The corrupted target's own outgoing edges `k←j` still change by `+δ_k`, so a single fault is observable through target edges; but for joint dictionary conditioning, if the `A_{i←k}` blocks are small/rank-deficient in many directions, the star signature shrinks and is easily confused with clean noise in the corrupted target's residual. Conversely, if `||A_{i←k} δ_k||` is large for clean targets `i`, don't-care/over-amplification makes the clean-target edges strongly anomalous, increasing the chance that node scores or ranking pick the wrong source (wrong-modality intervention).

### 2.3 3-to-1 context contamination (`C1`) as a structural failure mechanism

For a linearized 3-to-1 predictor, write `f_i(z_{-i}) = Σ_{l≠i} W_{i,l} z_l + c_i`. Under an additive fault `δ_k`:

- If target `i = k`: `r_k` changes by `+δ_k` (since `z_k` is the target and is not in its own context).
- If target `i ≠ k`: `r_i` changes by `-W_{i,k} δ_k` because the corrupted modality `k` is in the 384-d context.

Thus **all four** residuals can change under a single corrupted modality. The observed `C1` ranking is the arg-max of standardized residual energies `||r_i||`, so it selects a clean modality whenever `||W_{i,k} δ_k||` (after standardization) exceeds `||δ_k||` for some `i ≠ k`, or when the corrupted target's residual grows less than a clean target's context-contaminated residual. This is a concrete mechanism for CMJ-0C2's wrong-modality and missed-localization failures (e.g., EEG_noise missed/wrong shares and EOG_noise wrong-modality `0.3245`). Pairwise edges avoid 3-way context contamination because each edge uses a single donor and a single target; however, asymmetric transfer and clean physiological disagreement still create ambiguity.

### 2.4 Physiological disagreement and clean residual covariance

Clean embeddings are not generated by a single linear conditional relationship with independent residuals. Even on clean source data, residuals have:
- **Nonzero mean/scale by dimension** (bias from regularization and ~48k fit epochs from 54 participants, unpenalized intercept but shrinkage of slopes),
- **Strong cross-dimension and cross-edge correlation** because modalities share sleep-stage state, subject physiology and encoder nonlinearity; adjacent edges share target/donor embeddings,
- **Heavy tails / nonstationarity** across sleep stages, subjects and time due to artifacts, stage transitions and natural cross-modal discordance,
- **Autocorrelation within participants** across consecutive 30-s epochs, which reduces the effective sample size for tail quantile calibration relative to treating epochs as independent.

A **natural physiological disagreement** in one modality can therefore produce a large clean residual on all incident edges (a clean star pattern) that mimics a single-node fault. Marginal per-edge calibration can assign it a tail probability, but across 12 edges/4 nodes the union/max statistic accumulates false positives; dependencies and participant heterogeneity can make the realized clean FPR far above nominal (CMJ-0C2 observed `residual_ridge` clean FP `0.094432` despite per-target 99th-percentile thresholds). Full covariance whitening `Σ^{-1/2}` would downweight directions with high natural variance, but with `d = 128` per edge and only 18 calibration participants (~thousands of correlated epochs) the sample covariance is poorly conditioned and needs shrinkage; whitening also transforms block-sparse group norms and can destroy the simple identity-block structure of `D_k`. **Identifiability and false-positive control are coupled:** directions that are easy to attribute may also be directions of high natural variability.

### 2.5 Block-sparse inverse-problem identifiability conditions

For `r = r_clean + D a + ε` with `a` block-sparse and noise/whitening covariance `Σ`, unique block support requires conditions such as:
- **Block spark / no-collinearity:** for the target support `S`, `D_S` has full column rank and no block `D_k` for `k∉S` lies in the span of `D_S` in the whitened metric after accounting for within-block structure. With 4 blocks each of dimension 128, the dictionary is heavily underdetermined unless the support is explicitly sparse (single-fault primary or strong group penalty).
- **Restricted eigenvalue / irrepresentable-type conditions:** group-lasso support selection requires the columns of inactive blocks to be sufficiently incoherent with active blocks given `Σ^{-1/2}D`; correlated event templates (e.g., EEG and EOG physiological coupling) can violate this and cause split/merged attribution.
- **Within-block correlation:** blocks are 128-d embeddings with correlated coordinates; block-sparse Bayesian methods (R7) and group lasso use block norms, but if blocks have strong intra-block correlation, a standard group penalty may under/over-shrink; whitening within blocks or block-specific scaling changes the estimator and must be pre-specified.
- **Noise/robustness:** heavy-tailed clean residuals make Gaussian group-lasso likelihood mis-calibrated; calibration thresholds and robust loss/trimming choices are unresolved (`ATTR-SOLVE-01`).
- **Single-fault vs multi-fault:** the primary proposition tests one corrupted modality per epoch; multiple simultaneous corruptions or a global common-mode shift are not identified by the pairwise graph in the ideal difference case and should be reported as diagnostics, not claimed as solved.

Therefore **pairwise consistency does not guarantee correct localization**; C3 can only help if the realized dictionary is sufficiently well-conditioned and the single-fault/clean-residual assumptions hold. It may also fail in an informative way (e.g., attributing physiological disagreement to EEG/EOG), which is itself scientifically useful evidence against strong reliability claims.

## 3. Conditioning diagnostics from the historical audit

Read-only SVD of the 12 saved CMJ-0C2 standardized ridge predictor weight matrices `W ∈ R^{384×128}` (`s{seed}_{mod}_W`) shows all 12 have numerical rank 128, with singular-value condition numbers `σ_max/σ_min` ranging from **3,100.8** to **25,738.7** (median ≈ 4,434.2). EMG predictors have the largest condition numbers (≈21,663–25,739); EEG/EOG/ECG are ≈3,101–5,755.

Interpretation:
- These are condition numbers of the raw standardized weight matrices, not of the residual covariance or of the fault dictionary `D`; they should not be over-interpreted as proof of non-identifiability.
- They do show strong collinearity/sharpness in the multi-modal context representation and large sensitivity of linear predictions to some input directions. Regularization `λ=1000` selected at the grid boundary shrinks slopes, but the standardized weights still exhibit high condition number (the intercept is unpenalized; standardization can amplify tiny-variance directions).
- For C2/C3, pairwise slopes `A_{i←j}` and the stacked dictionary `D` must be diagnosed directly: report singular values/rank of `D` (and per-coordinate identity-case rank deficiency), whitened dictionary conditioning, residual covariance condition/eigenvalue spectrum with shrinkage, and support stability under bootstrap/sensitivity perturbations. These diagnostics are pre-specified as mandatory outputs, not optional footnotes.

## 4. Corruption-operator mathematics and marginal-statistic invariance

The new corruptions are designed to distinguish **trivial scalar-quality detection** from **cross-modal consistency**:

| Operator (proposed default; see proposal JSON for exact formulas) | Marginal-statistic invariance | Expected effect on quality vs cross-modal residuals |
|---|---|---|
| Channel permutation (EEG/EOG only; persistent within-recording permutation of channels) | Pooled flattened indicators (`zero_fraction`, mean, std, mean_abs, rms, max_abs, excess_kurtosis, line_length, clipped_fraction) are exactly invariant under channel indexing within a modality; per-channel marginals permute. | Quality C0 has essentially no new signal beyond threshold/FP distribution (pooled quality unchanged); embedding changes depend on channel-specific encoder filters. Good test of consistency. |
| Temporal desynchronization (circular roll by `τ` samples within each epoch) | Per-epoch sample multiset, mean/std/abs moments/kurtosis/max/zero/clipped fractions and PSD magnitude are preserved exactly; only the wrap boundary changes `line_length` slightly. | Quality nearly blind; cross-modal prediction changes depending on lag and encoder translation sensitivity; sign of lag can produce asymmetric residuals. |
| Same-subject epoch substitution (deterministic permutation/derangement of epochs within recording) | At `p=1`, the clean epoch-pool distribution and all per-epoch pooled quality indicator values are a permutation of clean values; across epochs quality score distribution is identical to clean (`TPR≈FPR` at any threshold). For partial `p<1`, mixture of clean and substituted same-subject epochs. | Quality has no systematic marginal signal; substitution breaks cross-modal epoch alignment and sleep-stage pairing. Embedding changes depend on stage and within-subject variability. |
| Gradual gain drift (multiplicative ramp across recording) | Mean/std/mean_abs/rms/max_abs/line_length scale predictably with `g_e`; zero_fraction, kurtosis, clipped fraction unchanged without clipping. Per-epoch distribution shape preserved up to scale. | Quality likely detects moderate/large drift via scale indicators; cross-modal residuals also change; tests incremental value of consistency over quality and clean preservation under drift. |
| Band-limited interference (additive narrowband Gaussian noise in [20,30] Hz) | Added zero-mean shaped noise with target RMS; out-of-band PSD change small; variance/RMS/std increase predictably; no clipping. | Quality detects via variance/line-length shifts at sufficient amplitude; cross-modal residual detection may help for low amplitudes/modalities; tests spectral narrowband threat. |
| Existing dropout/noise (exact CMJ-0B laws) | Dropout zeros selected modality (`zero_fraction=1`); noise adds clipped Gaussian `σ=3.0` with exact CMJ-0B seed law. | Quality detects dropout/noise extremely well except EMG_noise quality blind spot; retained for historical comparability. |

For circular temporal shift, the wrap boundary edits one adjacent-difference term per channel; `line_length` changes by at most a `1/(T-1)` fraction of the boundary jump relative to the average absolute first difference. For epoch substitution at full derangement, the multiset of per-epoch quality vectors is preserved exactly, so a quality-only score calibrated on source clean has the same distribution at validation clean and substituted streams; its TPR at fixed FPR should be ≈ FPR unless finite-sample/threshold effects intervene. These invariances are **sanity checks on the corruption operator and on trivial baseline behavior**, not guarantees about learned encoder sensitivity.

## 5. Statistical calibration and matched false positives

Let `S(x) ∈ R^4` be a vector of per-modality nonnegative anomaly scores (quality, residual ranking, node graph, attribution, or fused) and `t ∈ R^4` a threshold vector. The deployable policy triggers if `max_m S_m(x)/t_m > 1` strictly, and predicts `argmax_m S_m(x)/t_m` with canonical first-occurrence tie rule. In CMJ-0C2, `t_m` was the pooled 99th percentile of source-calibrate clean scores; the nominal per-modality tail is 1%, but the max-over-four clean rejection rate would be roughly 4% only under independence and equal transportability; participant heterogeneity, dependence and distribution shift can push it higher; CMJ-0C2 observed 9.44% for `residual_ridge` and 7.57% for quality.

For CMJ-0C3-E, matched false-positive comparisons require:
1. **Calibration on source-role clean data only** (fit/select/calibrate participants; no validation data, no validation labels). Thresholds for each policy and target are computed from clean calibration residuals/scores before validation access and frozen in a receipt.
2. **Participant-equalized calibration:** choose a threshold targeting a specified participant-equal-weighted clean rejection rate `α` (e.g., `α=0.05` primary, `0.01` sensitivity) by computing per-participant clean score quantiles on calibrate-role participants and taking their empirical quantile across participants, or an equivalent calibrated union rule. This avoids pooled-epoch weighting by long recordings and reduces sensitivity to participant heterogeneity. The exact scheme is unresolved `MATCH-FPR-01`.
3. **Matched comparison:** detection/localization metrics are reported at the common frozen target `α`; report realized validation clean FPR and AUROC/AUPRC. If an arm's realized clean FPR differs materially from `α`, report it as a calibration failure rather than comparing unadjusted TPR. Clean preservation gate uses clean headroom/deficit and clean FPR together.
4. **Exploratory inference:** participant-level seed-averaged metrics; paired participant bootstrap with 10,000 replicates, PCG64(2030), shared index matrix across arms/conditions; equal participant weighting; two-sided percentile 95% exploratory CIs; no p-hacking/multiplicity claims; per-class F1 and collapse warnings. Detectability of any policy is bounded by encoder sensitivity and threshold transportability; absence of validation distribution shift is not assumed.

## 6. Unresolved assumptions and required diagnostics

The following assumptions are not silently resolved by the proposal; they are tracked in `CMJ_0C3_GAP_REPORT.md`:
1. Additive embedding-space fault model and single-fault primary assumption (`ATTR-DICT-01`, `ATTR-SOLVE-01`).
2. Analytic pairwise dictionary vs empirical/synthetic-response dictionary; primary avoids synthetic supervision but cross-checks are needed (`ATTR-DICT-01`).
3. Diagonal vs shrinkage covariance whitening and within-block scaling (`ATTR-SOLVE-01`).
4. Choice of node/edge aggregation and threshold calibration (`PAIR-GRAPH-01`, `MATCH-FPR-01`).
5. Fusion rule for quality + consistency (`FUSE-01`).
6. Exact new corruption operators/severities and statistical invariance tolerances (`CORR-*`, `GATE-01`).
7. Separation of source-only ridge-grid expansion from reliability comparisons (`RIDGEGRID-01`).
8. Transportability of clean calibration from source-calibrate to validation participants and temporal autocorrelation in tail estimates; report realized clean FPR, participant-level diagnostics and bootstrap uncertainty.

## 7. Implications for protocol design

- Keep quality-guided ridge as the strongest internal baseline; never compare a structured arm only against a weak unimodal baseline.
- Pre-specify matched-FPR calibration and clean-preservation gates; report clean FP and missed/wrong decomposition for every policy and condition.
- Treat `C1` 3-to-1 residual ranking as historical comparator (retire as primary mechanism), evaluate `C2` pairwise graph and `C3` analytic block-sparse attribution against it, and evaluate `C4/C5` incremental value over quality.
- Predeclare the quality-insensitive corruption suite (permutation/desynchronization/substitution) for incremental-consistency gates; report gain-drift/interference/noise/dropout descriptively and under the same matched FPR.
- Include mandatory rank/conditioning/whitening/support-stability diagnostics for `D`, residual covariance and node/attribution scores, even if gates fail; preserve all failed logs.
- Do not initiate CMJ-0C3-E, CMJ-0M or CMJ-1 until the researcher resolves the decisions and approves a frozen protocol.

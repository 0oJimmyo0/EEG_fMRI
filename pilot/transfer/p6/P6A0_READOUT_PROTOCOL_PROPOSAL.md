# P6-A0 — Prospective Ridge Readout Protocol Proposal

Status: **prospective new-protocol specification only; P6-A0 performed no Ridge fit, selection, prediction or scoring, and no retrospective modification was made to P5-B1, P5-B0, P3 or any historical config/code/result.** Historical P5-B1 continues to use its frozen P5-B1 frozen contract (`P5B0_CONFIG.json`/`P5B0Q_EVALUATION_CONFIG.json`) unchanged.

## 1. Historical readout facts inspected read-only

- **Historical alpha grid:** `np.logspace(-7, 3, 11)` = `[1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]` (one-decade spacing) in `pilot/transfer/t1/core.py` (`ALPHAS_NORMALIZED`) and P5 configs.
- **Penalty convention:** sklearn `Ridge(alpha=alpha_actual, fit_intercept=True, solver='svd')` where `alpha_actual = alpha_normalized × n_fit_rows` on the current fitting partition; features standardized with a `StandardScaler` fitted only on fitting rows (`ddof=0` mean/scale; zero-variance handling frozen/checked); no target-derived feature transform.
- **Selection:** matched three-fold participant-grouped inner partitions for Arm A (P5-B0/A: inner partitions depend only on sorted allocated participant set; inner fit/validation frame budgets `2B/3` and `B/3`; fit scaler/target variance only inside inner-fit); inner validation metric participant-macro ROI-macro normalized MSE; alpha chosen by minimum of mean inner score curve; implemented tie rule `min(alpha_grid, key=lambda a: (alpha_curve[a], a))` (`p5b0_fitting.py` lines 289–290).
- **Tie-break wording defect:** generated Arm A fit metadata in historical `p5b0_fitting.py` line 306 describes `lowest normalized alpha` as `(stronger regularization)`, which is mathematically inverted; see `P6A0_EXTERNAL_FEEDBACK_AUDIT.md` §2. Correct interpretation: lower alpha = smaller L2 penalty/less shrinkage/higher effective df; higher alpha = stronger regularization. A prospective correction ledger records this; historical files are preserved byte-identically.
- **Effective df convention:** on standardized fitting design singular values `s_i`, `df(alpha_actual) = Σ_i s_i²/(s_i² + alpha_actual) = Σ_i s_i²/(s_i² + alpha_normalized × n_fit)`; intercept is handled separately by sklearn `fit_intercept=True` (not part of reported feature effective df). Arm C-fixed targets `rho=0.01` fraction (`target_df=rho×n_fit`) via bisection on fitting-partition singular values; not used to select alpha in Arm A.
- **Historical empirical context (not a reason to alter P5-B1):** primary P5-B1 Arm A `BP_N3` selected normalized alpha `1000` in 16/48 configurations, mean `390.625`, min `10`, while `BP_N9` never hit upper boundary; no lower `1e-7` hits across Arm A 384 configurations. This motivates preset extended-grid/boundary reporting for future experiments, not retroactive reanalysis of P5-B1.
- **Historical P5-B1 fixed artifacts:** configs/code hashes (`20a6c884…0010b8`), private predictions/targets/one-shot `SCORING_COMPLETE`, P5 results and exposed locked-test status are preserved untouched; no retrospective re-scoring under extended grid is authorized or performed.

## 2. Proposed new-protocol alpha grid

Use an extended one-decade grid that strictly contains the historical 11-point grid and preserves its lower endpoint and spacing:

```
1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 10000, 100000
```

- Construction: `np.logspace(-7, 5, 13)` (13 points, one decade spacing) rather than ad hoc irregular points; this preserves every historical grid point and adds `10^4` and `10^5` only at the upper end. No points below `1e-7` are added unless a separately justified future amendment is frozen before outcomes (not proposed here).
- Keep normalized-alpha penalty convention `alpha_actual = alpha_normalized × n_fit_rows`; because `alpha_actual` is sample-size normalized, the same normalized grid is comparable across budgets/allocation N; effective df still varies with feature singular spectrum/dimension, which must be reported.
- Freeze extended grid, solver settings, selection folds, target normalization and tie rule in P6-B0 before any new outcome access; do not alter grid after seeing P6-B1/multi-model results. P5-B1 historical grid remains frozen history.

## 3. Selection, tie-breaking and boundary reporting

### 3.1 Grouped inner validation

- Use deterministic participant-grouped inner folds created **only from the allocated fitting participants/frames** of the corresponding outer training fold/budget; no unallocated discovery participants, no development/exposed-test data, no external labels.
- Preferred prospective protocol: matched participant-grouped inner selection where the same inner partition structure/frame budgets are used fairly across representation families and seeds; for 3-fold Arm-A-style selection, inner fit/validation frames remain `2B/3` and `B/3` of allocated budget, participant-disjoint; for nested LOPO or other fold counts, predeclare and keep identical across representation families/random seeds. The frozen P6-B0 protocol must state the exact inner partition seed/payload and verify participant disjointness, budget equality, no frame overlap leakage between inner-fit and inner-validation? (temporal overlap of EEG/BOLD windows is inherent in continuous recordings; record unique waveform coverage and do not misrepresent nominal frames as independent; inner fit/validation frame sets must not share the same target frame index within an allocated segment; report autocorrelation caveat.)
- Selection objective: participant-macro, ROI-macro inner-validation normalized MSE using training-only inner-fit reference mean/variance; target common-reference outer variance is evaluator-only and never used to fit/select. For new multi-representation protocol, define target normalization once in P6-B0 and keep identical across all arms; budget-local NMSE/other metrics are secondary and never used for selection unless predeclared primary selection metric.
- Outer refit: after inner selection, refit scaler + Ridge on all allocated outer-training observations (same allocated participants/frames, all B budget) with selected `alpha_actual = alpha_normalized × n_fit_outer`; evaluate on outer-held-out participants/frames only. No outer/held-out/exposed-test axis used for selection.

### 3.2 Tie-breaking (prospectively corrected wording)

- Rule: choose the candidate with minimum inner-validation objective; **if and only if two or more candidates have exactly equal objective (exact floating-point equality of the saved curve values under frozen precision), choose the lowest numeric `alpha_normalized`**. This is deterministic and independent of grid iteration order.
- Correct semantic wording for all new protocol texts/metadata: **“lowest normalized alpha on exact tie (weaker L2 penalty / less shrinkage)”**; do not copy the historical mistaken “stronger regularization” parenthetical. For any fixed-complexity/other parameter selection, state its own monotonic direction separately (for complexity fraction `rho`, lower `rho` means smaller target df/stronger shrinkage).
- Report near-tie diagnostics descriptively (best-to-second objective gap, number of alphas within predeclared relative gap), but do not redefine an exact tie with an outcome-chosen tolerance. Exact ties should be counted and reported; if a numerical near-tie policy is needed, freeze its tolerance before P6-B0 and label it near-tie reporting, not tie resolution.
- Keep inner selection rows/curves/counts in private provenance; public reports contain aggregate boundary/tie counts and anonymized curves only, never participant/scan identifiers or private arrays.

### 3.3 Boundary-hit reporting

For every model/family/reporting arm and every condition (`budget`, `N`, `universe`, `draw`, `outer fold`, seed/pretrained vs random), report explicitly:

1. Exact selected normalized alpha distribution (counts at each grid value; min/median/mean/max; quantiles).
2. **Boundary-hit table** separating:
   - lower boundary `1e-7`;
   - historical upper boundary `1e3` (not a grid endpoint in the extended 13-point grid, but report how often selected `1e3` vs newly added `1e4/1e5` to compare with historical behavior);
   - new intermediate point `1e4`;
   - new extended upper boundary `1e5`;
   - interior selections.
3. Counts/percentages by condition and overall, with denominators explicit; report exact achieved `alpha_actual`, effective df (min/median/mean/max), effective-df fraction `df/n_fit`, and whether multiple conditions hit the same boundary.
4. Interpretation rule: no automatic “boundary = invalid” or arbitrary cutoff; report saturation transparently. If a future model remains at extended boundary, treat as a prespecified sensitivity/technical limitation to report (consider a separately authorized wider grid only if predeclared before outcomes; do not silently expand). Historical P5-B1 `1e7..1e3` results remain as frozen; no retrospective re-selection is reported as P5-B1.
5. For Arm C-fixed or any complexity-target control, report target/achieved df relative error and boundary/bisection diagnostics separately rather than alpha-grid boundary counts alone.

## 4. Training-only standardization and numerical verification

- **Standardization:** column mean/std fitted on the current fitting observations only (`StandardScaler` equivalent `ddof=0`, fit intercept via Ridge); zero-variance feature handling predeclared (e.g., drop zero-variance columns or set scale=1 with zero centered column; historical `StandardScaler` behavior must be qualified and kept identical across models/arms; report counts, finite check). Never fit scaler on outer-held-out, exposed-test, development, unallocated discovery frames or targets. For multi-model/19ch bridges, standardization is per candidate feature matrix and per fold, not on all 12 participants concatenated before splits.
- **Expected 19ch model feature dims/cache planning:** band power 380; logcov760; combined1140; CBraMod 800; LaBraM 800; REVE 512; EEGPT 2048; UBM 768; Brain-OF 256. More dimensions are unconstrained by models but Ridge handles rank/shrinkage with effective-df diagnostics; no feature dimension may silently change after P6-B0 freeze.
- **Solver/numerical checks:** primary sklearn `Ridge` with `solver='svd'`, `fit_intercept=True`, `alpha=alpha_actual`, float64 arrays; build an independent reference (e.g., SVD/normal-equation-free pseudoinverse or augmented SVD) to verify coefficients/intercepts/predictions/effective df on synthetic and representative real folds within predeclared tolerances (e.g., predictions/coefs/intercepts/curves/df tolerances specified before any scientific outcome; historical P5 used prediction `1e-5` abs/rel, selected alpha exact, df `1e-8`, etc.; P6-B0 will define its own frozen tolerance). Check:
  - singular values/eigenvalues from fitting-partition standardized matrix match independent implementation (`numpy.linalg.svd` / `scipy` reference);
  - `df(alpha)` formula matches `trace(X (X^T X + alpha I)^-1 X^T)` / SVD sum within tolerance (intercept handled consistently);
  - alpha grid values/generation exact, monotonic ordering, exact equality of historical subset points to historical grid; boundary counts reproducible from saved curves/selected alpha;
  - selected alpha equals independent argmin/tie rule; inner/outer target normalization matches frozen reference; predictions/coefficients deterministic across reruns/precision policy;
  - no non-finite values; rank-deficient/collinear features produce finite regularized solution; zero-variance features handled as frozen;
  - all configurations/conditions complete coverage; no missing/dropped scans/participants/frames; no target/role leakage; receipts bind code/config/features/splits/targets/env/precision.
- **Precision:** freeze float64 readout computation; feature extraction dtype (float32/float16/autocast) frozen per model and identical between pretrained/random; if features cached float32, standardize/Ridge in float64 after deterministic cast, document tolerance and independent replay.
- **Effective-df and boundary sensitivity:** for each model/budget/N report achieved effective df and alpha distributions; for fixed-complexity comparisons target df/rho must be explicit. Do not use raw alpha across budgets without normalization.

## 5. Fold-local PCA controls (dimension-matched, leakage-safe)

PCA controls are for readout/representation geometry sensitivity (P6-D/P6-B1 prespecified sensitivity), not a claim that PCA fully isolates learned geometry.

1. **Fit scope:** for every inner fold, center/scale features using **only allocated inner-fitting observations**, fit PCA components using **only those allocated inner-fitting observations**; transform allocated inner-validation observations using that fitted basis for selection. For the final outer refit, fit scaler+PCA using **only allocated outer-training observations** and transform outer-held-out observations with that refitted basis. Do not fit PCA on all discovery participants, unallocated frames, outer-held-out participants, development or exposed-test data; never use PCA fitted on one allocation/budget for another allocation/budget until the corresponding allocated outer training set includes those observations and is authorized.
2. **Dimension match:** prespecify target PCA output dimensions matched to the comparison representation (e.g., match conventional 1140 to candidate dimension if feasible, or match lower-dimensional foundation models up to 512/800 etc.; choose a fixed set of target dimensions in P6-B0, such as min(nominal dimensions) and selected common dimensions) and report realized rank. Because centering removes one df, rank ≤ `min(n_fit_allocated - 1, d)`; at B=720 with 1924-d conventional features, a 1924-component PCA cannot be realized from only 720 allocated rows. Report rank caps/singular-value variance explained; do not import unallocated observations to overcome rank limit. For fair comparisons, include PCA controls on both conventional and foundation feature blocks at matched feasible dimensions; do not compare PCA conventional to non-PCA foundation only.
3. **PCA readout:** apply same Ridge/alpha extended grid/grouped inner validation to PCA-transformed features (explained-variance normalization optional and must be predeclared identically); report PCA dimension, realized rank, trace/variance explained, selected alpha/effective df/boundary hits. Do not claim PCA “isolates geometry” or “matches capacity” in an absolute sense: PCA learns a data-dependent projection from allocated training rows, changes feature scales/geometry and its own basis estimation error; it only provides a prespecified linear dimensional/rotation control.
4. **Other reference/covariance transforms:** if any reference covariance (Riemannian tangent space) or whitening/PCA reference is used as a sensitivity, fit only inside the corresponding allocated training fold, refit outer, record hashes/verification; never replace primary log-Euclidean historical covariance silently.
5. **No extra supervision:** PCA/unsupervised transform uses only allocated EEG features, never target/BOLD outcomes, and no unallocated discovery observations; using unallocated discovery features would violate the fixed-supervision contract even though unsupervised.

## 6. Prospective validation and reporting checklist (to freeze in P6-B0)

- Freeze extended grid exactly `logspace(-7,5,13)`; confirm historical grid subset identity and document all constants in machine-readable config.
- Freeze inner validation scheme, target/common-reference normalization, tie rule wording, boundary table schema and PCA control dimensions before any outcome access.
- Synthetic numerics: rank-deficient/collinear/zero-variance/constant-target? (target near-constant should fail closed as historical), exact tie synthetic case verifies lowest-alpha rule and corrected wording; boundary test configs verify counts; independent refit/replay verifier.
- Real extraction/feature parity on authorized training-role qualification subset before full P6-B1; no dev/exposed-test access; resource caps and receipts fresh.
- Report all prespecified results (positive, negative, contradictory, boundary/under-determined) without lowering thresholds or changing grid after observing results; P5-B1 historical results remain unchanged and are not retroactively reinterpreted under the extended grid.

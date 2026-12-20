# CMJ-0C2 Gap Report — Unresolved Scientific Decisions Requiring Researcher Approval

**Status:** `DRAFT_PROPOSAL_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL`  
**Execution gate:** No real-data feature extraction, predictor/detector fitting, recovery evaluation, backbone retraining, dev_test/sealed access, online adaptation, SIGReg or CM-JEPA-TTA implementation is authorized until the researcher resolves the decisions below and approves a frozen protocol. This report accompanies `CMJ_0C2_PROTOCOL_PROPOSAL.json` and `.md`.

## 0. CMJ-0C2-P Task 1 documentation correction (completed)

- Corrected `acmmm/paper_b/cmj0c1/CMJ_0C1_FINAL_REPORT.md` §4: `C5_a0p1` fails the useful-gain screen (`+0.013432 < 0.02`) and has residual EEG-noise failure (`−0.052876`); it does not pass those checks or share `C4_a0p1`'s status. All numerical results, tables, protocols and historical receipts preserved unchanged; a correction note is in the report. `CMJ_0C1_VALIDATION_RESULTS.json` remains byte-identical.

## 1. Unresolved scientific decisions

Each ID is `UNRESOLVED_PENDING_RESEARCHER_APPROVAL` in `CMJ_0C2_PROTOCOL_PROPOSAL.json`. The proposal gives a proposed default for execution efficiency; none is silently adopted.

### SPLIT-01 — Source-train participant role partition and validation hold-out
- **Proposed default:** deterministic `PCG64(2041)` permutation of sorted source_train IDs → fit `54`, select `18`, calibrate `18`; validation `20` strictly final one-shot evaluation.
- **Alternatives:** fit 60 / select 15 / calibrate 15; fit all 90 and use validation for selection/calibration (not recommended: contaminates the only held-out validation partition); cross-fitted source roles.
- **Why unresolved:** controls training sample size, selection variance and calibration stability; encoder itself was trained on all 90 source_train participants, so source features are in-sample for the encoder regardless of predictor role split — validation must remain held-out for the only unbiased estimate.

### SEED-01 — Predictor/detector behavior across three frozen checkpoints
- **Proposed default:** fit/select/calibrate/evaluate independently per checkpoint seed 2027/2028/2029 and report per-seed plus seed-averaged metrics; do not pool embeddings across checkpoints.
- **Alternatives:** fit predictors on one seed and transfer to others; concatenate embeddings across seeds; average predictions across seeds.
- **Why unresolved:** each checkpoint defines a different latent geometry; cross-seed fitting is not semantically aligned, while per-seed fitting triples fitting cost and yields three reported results.

### FEAT-01 — Embedding normalization/projection and parity tolerance
- **Proposed default:** raw `128`-d pooled pre-fusion embeddings, no L2/whitening; predictor-specific fit-only standardization allowed; logit parity max abs `≤1e-6`, argmax exact.
- **Alternatives:** L2-normalize embeddings, PCA/whitening, use intermediate Conv features; stricter/looser parity tolerance.
- **Why unresolved:** normalization changes ridge/MLP residual scales, calibration and cross-modal distances; pooled pre-fusion 128-d embeddings are the prompt-specified representation.

### PRED-01 — Cross-modal context and target mapping
- **Proposed default:** for each target modality predict its clean 128-d embedding from concatenation of the three remaining modality embeddings (384-d); 4 targets × 2 families per seed.
- **Alternatives:** donor-only single-modality predictors (4×3=12 per family) or all subsets; predict fused representation instead of target embedding.
- **Why unresolved:** remaining-three context matches a unimodal corruption recovery setting, but pairwise donor models answer a different redundancy question and increase multiplicity.

### PRED-02 — Ridge regularization, standardization and selection
- **Proposed default:** unpenalized intercept, fit-only input/target standardization (`ddof=0`, eps `1e-8`), λ grid `{0.01,0.1,1,10,100,1000}`, per-target λ selected on select role by participant-mean normalized MSE; final fit on fit role only.
- **Alternatives:** higher/lower λ grid, pooled-epoch selection, separate λ per output dimension, no target standardization.
- **Why unresolved:** residual scale and predictor ranking depend on regularization/standardization; target standardization changes loss geometry for MLP comparison.

### PRED-03 — Lightweight MLP architecture and training
- **Proposed default:** `Linear(384,256) -> ReLU -> Linear(256,128)` (131,200 params), no dropout/norm, MSE standardized targets, AdamW lr `1e-3`, betas `.9/.999`, eps `1e-8`, wd `1e-4`, batch `256`, max 30 epochs, patience 5 early stopping on select-role participant-mean normalized MSE, restore best epoch, deterministic init seed = checkpoint seed.
- **Alternatives:** hidden sizes 128/512, GELU/SiLU, dropout, LayerNorm, weight decay/LR grid, multiple init seeds/ensembles, scheduler.
- **Why unresolved:** model capacity/training choices affect predictive quality, compute cap and comparability with ridge.

### CTRL-01 — Source-mean and temporally mismatched controls
- **Proposed default:** source-mean = constant fit-role clean target mean `mu_fit_m`; temporal mismatch = matched ridge/MLP evaluated with context embeddings circularly shifted by `+max(1,64 mod n)` epochs within the same participant while target remains at t; optional mismatch-trained refit control secondary only.
- **Alternatives:** mismatch via epoch permutation, participant swap, `±1`/`±32`-epoch shift, or refit control primary; source-mean from all source_train (not fit-only) or zero vector.
- **Why unresolved:** controls must isolate time-locked cross-modal coupling and trivial state/class mean baselines without leaking target epoch information; different mismatch distances create different autocorrelation baselines.

### CAL-01 — Residual calibration statistic and anomaly score
- **Proposed default:** calibrate-role source clean residual per-dim mean/population std; score = RMS of standardized residuals with eps `1e-6`; report raw L2 norm too.
- **Alternatives:** full covariance Mahalanobis with shrinkage/Ledoit-Wolf, conformal nonconformity score, PCA residual score, per-sample normalization, supervised residual classifier.
- **Why unresolved:** diagonal score is stable/cost-effective but ignores cross-dimension residual correlations; full covariance may improve detection with 18 calibration participants.

### CAL-02 — Detector threshold/clean rejection rule
- **Proposed default:** per-target/seed threshold = 99th percentile of calibrate-role clean score (target one-sided FPR 1%, linear quantile); diagnostic sensitivity at 5%/10%; freeze before validation.
- **Alternatives:** 5% FPR default, conformal guarantee construction, threshold selected on select role for desired F1/balanced accuracy, two-sided or per-condition threshold.
- **Why unresolved:** threshold directly controls clean deficit/false-positive interventions and detection-guided recovery; cannot be tuned on validation.

### DET-01 — Detection granularity and binary task
- **Proposed default:** per-epoch binary clean-vs-condition detection for each of eight conditions on the same 20 validation participants/epochs; recording-level diagnostic separately; no temporal smoothing.
- **Alternatives:** recording-level detection (trivial under whole-recording persistent corruption), block-level smoothing, multi-class 9-way detection as primary, event/onset detection.
- **Why unresolved:** corruption is whole-recording persistent; epoch-level detection measures local cross-modal anomaly and drives per-epoch recovery decisions, while recording-level performance is near-trivial.

### DET-02 — Simple signal-quality indicator set and aggregation
- **Proposed default:** per-modality, per-epoch nine indicators: zero_fraction, mean, std (`ddof=0`), mean_abs, rms, max_abs, excess_kurtosis, line_length, clipped_fraction_abs_ge_20; pool channels/time and standardize with calibrate-role clean statistics; scalar quality anomaly score RMS of standardized indicators; report per-indicator diagnostics.
- **Alternatives:** channel-wise indicators, spectral power/entropy/band ratios, autocorrelation, percentile/robust statistics, different clipping threshold, additional flatline/std thresholds.
- **Why unresolved:** a too-weak simple control exaggerates cross-modal residual value; a too-rich control may absorb residual detection signal; definitions must be prespecified.

### DET-03 — Detector family/features and fair comparison protocol
- **Proposed default:** primary 9-class multinomial logistic classifier (`clean` + 8 conditions) trained on source fit clean + synthetic corruption epochs for two feature sets—cross-modal residual features vs simple quality indicators—with identical linear classifier/hyperparameters, regularization grid `{1e-4,1e-2,1e-1}` selected on select role, AdamW lr `1e-3`, batch `256`, max 30 epochs, patience 5; threshold calibrated on calibrate clean. Secondary unsupervised calibration-only anomaly scores for both feature sets.
- **Alternatives:** unsupervised anomaly score as primary fair protocol (no synthetic detector labels); binary one-vs-rest classifiers per condition; per-modality binary detectors; full 512-d residual vectors vs 4 scalar residual scores; tree/MLP detectors; equal-threshold vs equal-FPR ROC comparison.
- **Why unresolved:** supervised source-synthetic detector can identify corruption modality/condition but uses synthetic corruption labels; unsupervised scores avoid that but may identify modality less accurately. Both feature sets must use identical protocol.

### REC-01 — Remaining-modality supervised classifier specification
- **Proposed default:** one per excluded target/seed: `Linear(384,5)` on remaining three clean embeddings (target modality excluded), unweighted cross-entropy, AdamW lr `1e-3`, wd grid `{1e-4,1e-2}` selected on select-role primary macro-F1, batch `256`, max 30 epochs, patience 5, no class weights.
- **Alternatives:** 2-layer MLP diagnostic, regularization grid, class weighting, train on source fit participants per excluded modality; include source model original classifier with missing branch zeroed.
- **Why unresolved:** classifier capacity sets the simple-control ceiling for recovery screens; a stronger classifier might outperform complex cross-modal reconstruction.

### REC-GUIDE-01 — Deployable detection-guided decision and intervention policy
- **Proposed default:** use primary 9-class source-trained detector; if calibrated non-clean decision is positive, apply chosen recovery arm to predicted condition's modality; otherwise output Source-Only. Oracle-guided uses true condition/modality separately; oracle clean-latent replacement only oracle.
- **Alternatives:** per-modality score thresholds/argmax with no learned condition classifier; expected-risk weighted intervention across detector posteriors; intervention only for high-confidence detections; modality-level detector trained pooling dropout/noise per modality; stream-level persistent decision.
- **Why unresolved:** deployable policy determines actual clean false positives, wrong-modality interventions and recovery gains; must be frozen before validation and must not access ground-truth condition/modality/labels.

### LAT-01 — Latent prediction metrics and task-relevant reconstruction definition
- **Proposed default:** raw-space MSE/RMSE/MAE/cosine/R²/normalized MSE per target/predictor/control/condition; R² reference held-out clean target mean explicitly declared; task relevance via frozen source classifier recovery primary F1 plus a source-fit linear task probe `Linear(128,5)` per target/seed on clean target embeddings evaluated on corrupted/predicted/clean embeddings (probe primary F1, accuracy, logit MSE/cosine).
- **Alternatives:** CKA/Procrustes/linear CKA, classification probe accuracy only, task probe trained on fused embeddings, using source gated classifier logits only, R² relative to participant-specific clean target mean.
- **Why unresolved:** numerical embedding MSE may not reflect task-relevant information; task-probe details and weighting are scientific choices.

### SCR-01 — Operational screening definitions and aggregation
- **Proposed default:** clean deficit max over clean conditions `<=0.01`; corruption recovery gain = arm F1 minus max of simple controls (`Source-Only`, masked fusion, mean imputation, remaining-modality classifier) under same guidance setting, requiring mean over eight conditions `>=+0.03` and no condition `<=-0.02`; detection AUROC mean over eight `>=0.80` and both primary EEG conditions `EEG_dropout`/`EEG_noise` `>=0.80`; report all per-condition values; no confirmatory claims.
- **Alternatives:** different control set (exclude/include Source-Only or include oracle as ceiling separately), require all eight conditions `>=0.03`, use minimum or median condition, require all eight AUROC `>=0.80`, per-modality rather than mean, separate oracle vs deployable criteria.
- **Why unresolved:** aggregation and control-set choices can change pass/fail; researcher should fix them before execution.

### STAT-01 — Bootstrap scope/shared index matrix and detection interval method
- **Proposed default:** 10,000 participant-clustered paired percentile bootstrap, `PCG64(2030)`, one shared `10000 x 20` index matrix across all contrasts, seed-average within participant before contrasts, two-sided 95% linear percentile exploratory unadjusted intervals; detection bootstrap resamples participants and pools epoch scores/labels per replicate.
- **Alternatives:** independent bootstrap index per contrast, stratified/participant-cluster AUROC via leave-one-participant-out or per-participant mean AUROC, multiplicity adjustments, BCa intervals.
- **Why unresolved:** resampling method affects AUROC/AUPRC interval interpretation with pooled epochs; many conditions/arms make multiplicity/exploratory framing important.

## 2. Approval checklist for researcher

Resolve/approve or amend:
- [ ] `SPLIT-01`: role split ratios/seed and strict validation hold-out.
- [ ] `SEED-01`: per-checkpoint independent fitting/evaluation.
- [ ] `FEAT-01`: raw embeddings/no normalization and parity tolerance.
- [ ] `PRED-01`: remaining-three-modality context target mapping.
- [ ] `PRED-02`: ridge λ grid/standardization/selection.
- [ ] `PRED-03`: MLP architecture/training/early stopping.
- [ ] `CTRL-01`: source-mean and temporal-mismatch control definitions.
- [ ] `CAL-01`: residual calibration score.
- [ ] `CAL-02`: threshold/FPR rule.
- [ ] `DET-01`: detection granularity/binary task.
- [ ] `DET-02`: simple signal-quality indicator set.
- [ ] `DET-03`: detector family/features (supervised primary vs unsupervised primary).
- [ ] `REC-01`: remaining-modality supervised classifier.
- [ ] `REC-GUIDE-01`: deployable detection-guided policy.
- [ ] `LAT-01`: latent metrics and task-relevant reconstruction definition.
- [ ] `SCR-01`: exact screen aggregation/control set.
- [ ] `STAT-01`: bootstrap interval method/shared matrix.
- [ ] Approve proposed future execution caps (two A6000 max concurrent, ≤2 GPU-h, ≤8 CPU-core-h, ≤2 GB storage, zero new acquisition) and profile-first guard.
- [ ] Explicitly authorize protocol freeze and execution after approval; until then **no execution**.

## 3. Resource estimate and preparation accounting

- **Preparation (now):** CPU-only documentation/protocol preparation; cap CPU `≤0.25` core-hours, GPU `0`, acquisition `0`; actual preparation usage is recorded in `CMJ_0C2_PREPARATION_VERIFICATION.json` / final response; no real-data extraction or predictor fitting occurred.
- **Future execution estimate:** profile-first; total estimated **~0.8 GPU-h**, **~3.0 CPU-core-h**, **~1.1 GB storage** (float32 embeddings ~832 MB: source_train clean 495.8 MB + validation clean 112.1 MB + validation corrupted-target-only 224.2 MB; plus predictors/residual stats/detector scores/metrics/receipts ≤250 MB), under proposed caps 2 h GPU / 8 core-h CPU / 2 GB / zero acquisition. Stop before exceeding 80% projected cap; no silent coverage reduction.

## 4. Open scientific risk notes

- Source encoders were trained on all 90 source_train participants; predictor fit/selection/calibration participant-disjointness cannot make source features out-of-sample for the encoder without forbidden retraining. Validation 20 remains the only fully held-out evaluation; this is disclosed as a limitation.
- Whole-recording corruption persistence makes recording-level detection trivial; per-epoch detection is proposed to measure local cross-modal anomaly relevant to per-epoch recovery.
- Majority-class collapse/prediction bias must be reported and never interpreted as recovery; failure to meet any proposed exploratory screen is a valid feasibility result and must not trigger post-hoc methodology changes.

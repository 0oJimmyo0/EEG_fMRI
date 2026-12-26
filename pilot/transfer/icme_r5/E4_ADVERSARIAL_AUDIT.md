# ICME-R5 Task 3 — Adversarial Audit of E4 Matched-Temporal-Block Experiment

Status: independent audit completed; no allocation, threshold, preprocessing or model-selection change made. All numerical reproduction uses committed public artifacts plus existing authorized discovery training-role caches/targets read-only.

- Independent verification checks: **125**, failures: **0**.

## 1. Manifest, participant, scan and temporal-block verification

- Frozen public manifest entries: 144 (48 A, 48 B, 48 C), independently rebuilt exactly from the frozen P6-B0 manifest.
- A/B identical participant slots: **True**; identical scan selections: **True**; A reproduces P6-B0 B720 N3 segments: **True**.
- Exact 720 observations per condition: **True**; support bounds 0–500 local (33–533 absolute): verified; all blocks within support.
- B three early/middle/late blocks × 80 frames per participant; C nine participants × 1 block × 80; B/C total blocks 9, lengths 80, 3 early/3 middle/3 late per draw: **True**; C balanced rotation across 12 draws (each slot 4 per position): **True**.
- B block frame-start difference 88 frames (184.8 s at TR 2.1 s; 36,960 samples vs 3,200-sample 16-s window): no unintended 16-s history overlap (**True**). Contiguous windows inside A/C blocks overlap by design; full-record preprocessing dependence remains.
- No outer-held participant scan in any allocation (**True**); scans are lexicographically first training scan per selected participant and match frozen outer folds.
- Feature caches have target-free metadata and valid hashes: **True**.

## 2. Nested validation and fold-composition differences

- All 144 allocations use the frozen P6-B0 3-fold participant-grouped inner partitions; fit/validation participant-disjoint; inner-fit 480 frames / inner-validation 240 frames per fold in every condition.
- **Important composition difference:** A and B (N3) use leave-one-participant-out inner folds: validation = 1 participant × 240 frames (A contiguous / B three separated 80-frame blocks), fit = 2 participants × 240 frames. C (N9) uses 3 validation participants × 80 frames and 6 fit participants × 80 frames. Frame counts match but participant composition differs; Arm A nested-alpha selection therefore sees different participant-level clustering across conditions. A/B share the identical inner-partition key per universe/draw; C uses the all-nine partition.

## 3. Training-only scaling, regularization, effective DF and common-reference isolation

- All 576 production records: n_fit_rows=720, 3 inner folds, 13-point alpha curve, Arm A selected alpha equals min inner-curve alpha with lowest-alpha tie rule; Arm C target effective df=7.2 (rho=0.01×720), max target relative error **4.934e-16**, max achieved-df absolute difference **3.553e-15**.
- Static implementation audit and qualification: scaler/design state fitted only on allocated training rows for inner folds and outer refit; held scans enter only `predict_params` after state/parameters; PCA disabled in E4; common-reference variance computed from all scans of nine outer-fit participants on 501 support and passed only to scoring (`scan_metrics`), never to fitting/selection.
- Condition A independently matches published P6-B1 B720 N3 means for all 8 variant×arm groups (max difference ≤1e-10): **True**. Independent raw-prediction/target recomputation of all 24 condition groups matches production private arrays with max abs diff **0.000e+00** and all 24 public condition CSV means/CIs/counts.

## 4. Remaining dependence and replay concealment audit

- Shared full-record EEG preprocessing (0.5-Hz FIR high-pass length ~6.605 s, release resampling and model/feature extraction full-record dependence) means blocks are not isolated windows even though nominal 16-s histories of B blocks are disjoint.
- B participants are a strict subset of the C nine-participant universe within each outer fold; B vs C changes both within-participant block repetition (3 blocks from same scan/participant) and participant diversity (9 distinct participants).
- B blocks from one participant share scan, participant physiology and preprocessing history; C blocks from different participants do not.
- Scan choice is frozen lexicographically first authorized training scan per participant; 3 of 15 training scans belong to participants with two scans, so only one scan per participant enters fitting; held evaluation uses all scans of held participants.
- Temporal positions in B are within-participant balanced (all 3 positions per participant); in C positions are balanced across draws via deterministic rotation (each slot 4 draws per position), not within-draw participant-balanced beyond 3 per position.
- Shared training core and overlapping 9-participant outer-fit universes across folds; participants n=12 only; draws/folds are not independent participants.
- E4 uses only primary 19ch C1/C2/F1/F2 ordered features; no M1/M2/pooling/PCA in E4; hidden preprocessing/feature extraction outside E4 remains fixed.

### Replay independence
- `e4_independent_replay.py` does not import `e4_temporal_block`, `e4_run`, or `p6b1_fitting`; it re-derives the manifest and independently implements SVD Ridge/fixed-df/scoring and matched 16739/0 checks (max prediction abs diff 2.15e-7).
- Shared-input/design caveats: it shares frozen P6-B0 design inputs, historical role/target loader, feature caches and block-design assumptions; independent arithmetic replay cannot detect a design-level confound. This audit independently decoded targets directly from release metadata/pickles and independently recomputed predictions→metrics for all 576 records/1152 arm arrays.
- Coverage gap: replay checks means/alpha/df/predictions/metrics but does not independently check bootstrap CIs/ESS/readout diagnostics. This audit independently recomputed CIs for all 24 condition groups and all six B−C interactions.

## 5. Six B−C representation interactions across Arms A and C

B−C gain = NMSE_B − NMSE_C (positive means C lower NMSE); interaction = (B−C gain for representation) − (B−C gain for C1); 95% CIs are participant-cluster descriptive bootstrap (seed 20261223, 10,000 resamples, sorted anonymized participant values to match frozen E4 convention).

| Rep | Arm | B−C gain | C1 B−C gain | Interaction mean | 95% CI | Neg/Pos/Zero (n=12) | Classification |
|---|---|---:|---:|---:|---|---|---|
| C2 | A | 0.0109 | 0.0333 | -0.0224 | [-0.0422, -0.0037] | 9/3/0 | negative |
| F1 | A | 0.0106 | 0.0333 | -0.0228 | [-0.0474, 0.0008] | 10/2/0 | inconclusive_ci_includes_zero |
| F2 | A | 0.0054 | 0.0333 | -0.0279 | [-0.0518, -0.0050] | 10/2/0 | negative |
| C2 | C | -0.0010 | 0.0185 | -0.0195 | [-0.0275, -0.0126] | 12/0/0 | negative |
| F1 | C | 0.0002 | 0.0185 | -0.0182 | [-0.0294, -0.0084] | 9/3/0 | negative |
| F2 | C | 0.0002 | 0.0185 | -0.0183 | [-0.0302, -0.0078] | 10/2/0 | negative |

### Positive / negative / inconclusive and readout sensitivity

- **Negative (CI entirely below 0):** 5 rows: C2/Arm A, F2/Arm A, C2/Arm C, F1/Arm C, F2/Arm C.
- **Positive (CI entirely above 0):** 0 rows: none.
- **Inconclusive (95% CI includes 0):** 1 rows: F1/Arm A.
- Readout sensitivity **C2**: Arm A interaction -0.0224 [-0.0422, -0.0037], Arm C -0.0195 [-0.0275, -0.0126]; same sign: True; class: `consistent_negative_both_arms_ci_below_zero`.
- Readout sensitivity **F1**: Arm A interaction -0.0228 [-0.0474, 0.0008], Arm C -0.0182 [-0.0294, -0.0084]; same sign: True; class: `negative_both_arms_but_at_least_one_ci_includes_zero`.
- Readout sensitivity **F2**: Arm A interaction -0.0279 [-0.0518, -0.0050], Arm C -0.0183 [-0.0302, -0.0078]; same sign: True; class: `consistent_negative_both_arms_ci_below_zero`.

## 6. Defect classification

- **Scientific implementation defects found:** none in E4 allocation arithmetic, block geometry, nested partitioning, training-only fitting isolation, effective-df matching, common-reference denominator isolation, or stored-prediction/metric reproduction; all checks passed.
- **Design limitations (not silent implementation defects):** inner-fold participant-composition mismatch between N3 and N9 for Arm A; B participants subset of C universe / B blocks repeated within participant; shared full-record preprocessing; shared training core; scan selection; replay coverage gaps noted above. These limit causal/completion interpretation and must be reported in claims.
- **Reporting/precision defects fixed separately in ICME-R5:** E6 metric-agreement aggregation/interpretation and E2 closure 0.0 claim; see `REPORTING_CORRECTIONS.md`.


## 7. Files / traceability

- Inputs: frozen `pilot/transfer/icme_internal/ICME_R2B_R4_E4_*`; independent target decode metadata; private E4 records read-only. Outputs: `task3_findings.json`, this audit, and reproduced interaction values carried into `FINAL_VERIFIED_RESULTS.csv`.


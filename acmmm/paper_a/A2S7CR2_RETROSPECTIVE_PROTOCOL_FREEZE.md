# A2-S7C-R2 Retrospective Protocol and Diagnostic Criteria Freeze

**Status:** frozen before any new diagnostic outcome, supervised rerun, probe fit or corrected score.  
**Starting HEAD:** `36c85dcee5d827bf2f20429374c756605971b89d` (`codex/acmmm-audit`, clean worktree, local = remote).  
**Date (UTC):** 2026-12-24.  
**Scope/authorization:** A2-S7C-R2 only. CPU <=24 core-hours; GPU <=8 A6000 GPU-hours; max 2 concurrent GPUs; new storage <=4 GiB; official reference transfer <=100 MB. CoMM supervised reruns under unchanged S7C methodology, dependent D1-D4 recomputation, cached-feature attribute diagnostics only. No other real-data training, new datasets, feature extraction, backbone training, architecture redesign, sealed access, package installations, ICME execution or historical modification. **STOP after A2-S7C-R2.**

## 1. Preservation and isolated outputs

Historical repository files and private stages `paper_a-a2s6b`, `paper_a-a2s7c`, `paper_a-a2s7a`, `paper_a-a2s7cr` are immutable. All new private outputs go under isolated stage `paper_a-a2s7cr2`; every write passes a resolved-path guard (`assert_isolated_output`) under that root. New public files use prefix `A2S7CR2_`. A SHA-256 manifest of historical public files and historical private stages is frozen in the new stage before new outcomes; preservation is re-verified at closeout.

## 2. Task 0 — Source findings frozen before diagnostics

- Historical `a2s7c_core.py:load_comm_seed_data()` line 88 sets inner validation modality-2 features to `pf["Z1_train_all"][p_va[:, 1]]` instead of `pf["Z2_train_all"][p_va[:, 1]]`. This transforms modality-2 validation source images through the modality-1 inner-fold PCA basis/mean.
- All other inspected paths (`a2s4_pipeline.fit_pca_pair_features`, A2-S4 fold/outer designs, A2-S5 `_preprocess`, A2-S6B/A2-S7C A2-S5 and D4-v2 transforms, outer/eval CoMM transforms) use modality-matched PCA transforms; a systematic source scan for analogous Z1/Z2 basis substitutions is part of Task 1 and will be recorded.
- Pinned official references hash-verified locally: CoMM `f1fc87f889892ac6d61ee31659e0f1c46c249d58`, MultiBench `49f9be224f342de005b7f001281f33df4301eb22`, EMAP `b14bed3dbb4b2bba417fa4974f113506e596483c`.

## 3. Task 1 freeze — CoMM correction and preprocessing qualification

1. Implement additive versioned loader `a2s7cr2_comm_v2.load_comm_seed_data_v2` in a new module; historical code untouched. Only change: inner `Z2_val = pf["Z2_train_all"][p_va[:, 1]]`. Preserve all other arrays, pair pools, labels, outer/eval transforms, task construction and budgets.
2. Independently reconstruct from cached source features/metadata (zero-production-import script):
   - source-image identities, train/test combo/name disjointness, official 2,400/200 image counts and 800/200 combos;
   - outer/fold train/validation pair pools from seed schedule and source-combo folds;
   - share/synergy labels from source attributes and official relation map;
   - PCA fit populations (unique source rows in each training pair pool only), basis/mean, coordinate centering/standardization, and train/validation/evaluation transforms;
   - split isolation: inner train/validation source rows disjoint, fold pools disjoint across folds, outer training pairs from train images only, eval pairs from test images only, no test row in PCA fit.
3. Parity tolerances: feature parity max abs <=1e-10; corrected target/logit parity <=2e-5; corrected vs historical arrays: Z1tr/Z1va/Z2tr/Z1ev/Z2ev/Z1tr outer unchanged, only inner Z2va differs by basis substitution; exact hashes for all unrelated historical artifacts.
4. Sentinel controls (all must be rejected by qualification):
   - modality swap (Z1/Z2 basis or feature streams exchanged);
   - basis substitution (historical Z1 basis used for Z2_val), including verifying historical mismatch >1e-3;
   - PCA component sign flip and column/rotation errors;
   - pair permutation / label misalignment;
   - evaluation/test leakage into PCA fit population or standardization;
   - source-role swap (test images in training pair pool).
5. Gate: independent preprocessing qualification receipt must pass before any supervised selection/refit. U1 selection invariance is verified as a negative control: all U1 records are exposed to the corrected loader, but because U1 ignores modality 2, corrected and same-platform historical-buggy-control U1 selection records must be identical; any U1 change is a gate failure.

## 4. Task 2 freeze — CoMM supervised reruns and dependent outputs

- Recompute all 140 CoMM selection records (2 tasks × 10 generation seeds × 7 architectures) and all 420 outer models (× 3 initialization seeds) with unchanged architectures, encoder width, hp grid `(1e-2,0),(1e-2,1e-4),(1e-3,0),(1e-3,1e-4)`, AdamW full-batch, max 240 epochs, patience 30, inner selection seed `20261223`, init seeds `42,1042,2042`, splits/pair pools/budgets (1024), labels, and metrics.
- Corrected training runs on CPU deterministic (`torch.set_num_threads(1)`); same-platform historical-buggy baseline selection is also replayed for all 140 records to separate defect effect from GPU-to-CPU platform drift. Corrigendum comparisons report corrected vs historical stored metadata and corrected vs same-platform buggy control; exposed records are all 140 and numerically changed records are those with nonzero corrected-vs-control differences.
- For every corrected CoMM outer teacher case recompute FULL and D1, D2, D3 and D4-v2:
  - D1 exact evaluation-reference product-marginal EMAP; D2 training-reference EMAP; D3 OLS linear additive projection on outer coordinates; D4-v2 matched ADD-class distillation preserving A2-S7C-R outer-coordinate teacher-target correction (inner teacher targets in outer teacher coordinates for inner source pairs; inner student features corrected inner-fold modality-matched PCA; same selection/refit/label-free policy).
  - Save corrected case arrays, teacher/student weights, metadata and hashes in new stage; historical `a2s7c` and `a2s7cr` files untouched.
- Combine corrected CoMM cases and corrected CoMM selection records with unchanged A2-S7CR non-CoMM A2-S5 corrected cases/selection records; rebuild metrics, L/U/G, KL decomposition, teacher-quality flags and strata, projection contrasts, classifications and aggregate tables using original multiplicities `M=192(L/U), 96(G), 72(D4 contrasts), 384(strata)` and practical margin 0.005 nats.
- Verify unrelated historical artifacts byte-identically preserved and historical public/private manifest unchanged.

## 5. Task 3 freeze — Synergy qualification diagnostics (predeclared)

Using existing cached ResNet-18 pooled 512-d features and source metadata only; no new extraction or fusion models.

- **Oracle:** official relation y=1 iff `(texture_i, color_j)` in `{(t, perm_seed[t])}`; must reconstruct cached labels 100% exactly on all allowed eval pairs/all seeds.
- **Prevalence baseline:** per-seed training-only outer-pair positive prevalence; constant probability; hard majority prediction.
- **Attribute probes:** L2 multinomial logistic regression (`LogisticRegression`, lbfgs, multinomial), training-standardized features (training-image mean/std, floor 1e-8), C grid `{0.001,0.01,0.1,1.0}`, C selected by 3-fold source-combo-disjoint CV on official train images minimizing multiclass log loss (tie smaller C), final fit on all 2,400 train images, evaluation only on official 200 test images. Primary attributes: texture (first slot) and color (second slot); shape secondary.
- **Feature spaces:** (a) cached pre-PCA raw 512-d features; (b) historical outer-fold d=32 PCA features fit on unique outer-training source images (`pca1` for first-slot texture, `pca2` for second-slot color; train/test transformed by the same training-only PCA).
- **Attribute-based relational predictor:** hard rule using argmax predicted texture_i and color_j under the official relation; soft probability `sum_t P_texture(t|i) * P_color(perm[t]|j)`. Evaluate binary metrics: prevalence, per-class recall, balanced accuracy, AUROC, AUPRC, calibration intercept/slope, NLL (probability clipped 1e-12), predicted-positive rate, Brier/ECE.
- **Corrected S7C model performance:** corrected CoMM FULL/D1-D4 predictions after Task 2; same metric family and prediction-distribution summaries (probability quantiles, predicted-positive rates).
- **Uncertainty:** paired t 95% CIs across 10 independent generation seeds for paired diagnostics (model minus prevalence baseline, raw minus d32 probe, relational minus baseline); exploratory diagnostic family, no change to the frozen primary S7C multiplicity. Cross-zero CIs are reported as inconclusive; all results retained.
- **Predeclared qualitative criteria:** oracle label agreement required exact; representation evidence if raw pre-PCA probe balanced-accuracy 95% CI lower bound >0.10 chance; PCA-loss evidence if paired raw-minus-d32 balanced-accuracy difference CI lower >0 for texture or color; relational-probe evidence if its balanced accuracy/AUROC CI lower >0.50 or AUPRC > prevalence on paired seed interval; S7C positive synergy utility is supported only if at least one primary interaction architecture × condition has paired NLL improvement vs baseline CI upper <0 and AUROC CI lower >0.50 and balanced accuracy >0.50 supported. Otherwise NOT_ESTABLISHED/INCONCLUSIVE is preserved. No causal claims from descriptive differences; separate representation insufficiency, PCA information loss, class imbalance, training/fusion limitations, and unresolved causes.

## 6. Task 4/5 freeze — architecture/reporting correction and independent verification

- Reinspect model definitions/specs/parameter counts/gradients/optimization without changing specs. Correct the A2-S7C-R prose inconsistency: MIF K=20 has `output_dim=3`, so centered-logit rank bound is `min(3+1,19)=4`, not 2. Distinguish binary K=2 scalar heads (MIF/LRTF output_dim=1 with K−1=1: not a multiclass bottleneck) from multiclass scalar bottlenecks (MIF K=6/K=10) and low-output bottlenecks (K=20 MIF bound 4, LRTF bound 6, CONCAT bound 12). Report empty/insufficient teacher strata separately from statistically unsupported results.
- Zero-production-import independent verifier: independent source-to-feature reconstruction; representative supervised hyperparameter/epoch selection replay; representative supervised/D1-D4 refits and predictions; full metric/inference/classification reconstruction; positive/negative tamper and leakage controls; historical preservation; complete regression suite. All attempts/failures/amendments/resources receipted.
- Deliverables: versioned erratum, corrected scientific report, synergy qualification report, aggregate tables, frozen config, machine-readable receipts, tests and governance records.

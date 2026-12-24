# A2-S7C-R Independent Methodological Audit and D4 Correction — Implementation Audit

**Repository:** `0oJimmyo0/EEG_FMRI` · **Branch:** `codex/acmmm-audit` · **Worktree:** `.work/acmmm-audit`  
**Starting HEAD:** `8ffbab8f3a33915e1b3c80608d1529d0f79ec818` (verified clean; local = remote at startup)  
**Audit freeze commit:** `42e644cbfd0d1b9f7134f92a35830a767e0dedf2`  
**Final HEAD:** see closeout section / repository state after verified commit.  
**Scope:** existing development artifacts only; diagnostic D4 refits; no new supervised teacher training, datasets, backbone extraction, sealed/reserve access, package installation, unrelated branches, ICME execution, or manuscript preparation.

## 1. Preflight, governance and frozen criteria

- Worktree, branch and local/remote HEAD `8ffbab8fe...` verified clean before any read or diagnostic.
- Read: `MEMORY.md`, `AGENTS.md`, `acmmm/planning/HANDOFF.md`, `DECISION_LOG.md`, `DATA_STORAGE_LEDGER.md`, A2-S4/A2-S5/A2-S6A/A2-S6B/A2-S7A/A2-S7B/A2-S7C reports, frozen configs, source and public receipts. Private historical stages `paper_a-a2s6b`, `paper_a-a2s7c`, `paper_a-a2s7a` were read only.
- Skill activation evidence recorded in `A2S7CR_SKILL_ACTIVATION.md` SHA-256 `6baa3fedec2ea9d2f6f36eb6ec8fb5ca6acfcdab4c8f0c70f76d8a5de0b60c3e` (all three mandatory skill files read before source inspection; hashes recorded).
- Retrospective criteria and correction procedure frozen **before** any new diagnostic outcome:
  - `A2S7CR_RETROSPECTIVE_AUDIT_FREEZE.md` SHA-256 `9c69a61805b3f0a688ed23a4d5568921dca54d96cb5e7edaf438e10b1d6b03c6`
  - `A2S7CR_FROZEN_AUDIT_CONFIG.json` SHA-256 `13697a880e4a545e94d1a91d54e4a0caac22f7dbce26a33ffe37d30395a1970e`
- Official pinned implementations inspected: EMAP `jmhessel/EMAP_EMNLP2020` `b14bed3dbb4b2bba417fa4974f113506e596483c` (`emap.py` SHA `7596430f...`), MultiBench `pliang279/MultiBench` `49f9be224f342de005b7f001281f33df4301eb22` (`common_fusions.py` SHA `f2ac6316...`), CoMM `Duplums/CoMM` `f1fc87f889892ac6d61ee31659e0f1c46c249d58` (`dataset/trifeatures.py`, `main_trifeatures.py`); local pinned refs reused (zero transfer).
- Historical artifact SHA-256 manifest frozen in the new private stage (`manifests_v1/historical_manifest_v1.json`, 966 public files + 5,406 A2-S6B + 6,196 A2-S7C + 31 A2-S7A private files). No historical file was overwritten.

## 2. Task 0/Task 1 — D4 coordinate-system audit

### 2.1 Verified defects

**D1 (primary defect, IMPLEMENTATION_DEFECT) — inner-fold D4 teacher targets evaluated in independently refitted inner-fold PCA coordinates instead of the frozen outer teacher coordinate system.**

- Affected source: `a2s6b_project.py` lines 83–89 (`inner_data` built with `preprocess_outer` refitting PCA on each inner fold) and lines 143–148 (`_forward_logits(model, idata["Z1tr"], idata["Z2tr"])`, `...Z1va, Z2va`) feeding `train_d4` selection targets; `a2s7c_core.py` `iter_instances()` lines 395–404 (same inner refit for A2-S5) and `load_comm_seed_data()` lines 77–89 (CoMM inner refit), consumed by `a2s7c_project.py` `_d4_fit_for_teacher()` lines 48–55.
- The frozen outer teachers are trained on outer-fold PCA coordinates (`preprocess_outer` with outer `tr_idx`; CoMM `fit_pca_pair_features` on outer pair prefix). During D4 inner selection and inner training-target generation, the historical code evaluated these frozen teachers on coordinates from independently fitted inner-fold PCA (different centering, basis rotation/orientation, signs, and score scaling) for the same raw observations/pairs. Teacher logit targets were therefore off-manifold relative to the teacher's trained coordinate frame.
- Quantitative audit across all affected cases (`a2s7cr_task1_coordinate_audit.py`; receipt `A2S7CR_TASK1_COORDINATE_AUDIT_RECEIPT.json`):
  - A2-S6B: 480/480 cases exceeded 1e-3 max absolute logit difference (median case max 8.449, overall max 289.206, worst `har_ag__d8__f1__s42__MIF`); inner coordinate max difference 46.52.
  - A2-S7C: 840/840 cases exceeded 1e-3 (420 A2-S5 + 420 CoMM; median case max 9.810, overall max 506.263, worst `s5__har_ag__f3__LRTF__s42`); inner coordinate max difference 46.52.
  - Production-vs-audit outer/inner preprocessing parity was exact (0.0 max abs) for our exact reimplementation; outer teacher parity against historical stored float32 logits was <=5.34e-5 (float32 GPU/CPU accumulation; logit scale explains relative rounding; not a coordinate difference).
  - Historical causal attribution (`A2S7CR_TASK1_HISTORICAL_REPLAY_RECEIPT.json`): replaying the historical inner-frame selection rule exactly reproduced stored historical D4 metadata on representative cases (`enrico_sw__d32__f0__s42__CONCAT`, `s5__enrico_sw__f0__CONCAT__s42`, `cm__comm_synergy__seed42__CONCAT__s42`, `cm__comm_share__seed42__CONCAT__s42`): selected lr/wd/epochs exact, `mean_inner_val_mse` absolute difference 0.0, inner-fold best epochs exact. Corrected outer-frame targets produce different targets and changed selected configurations/epochs.

**D2 (additional verified defect, IMPLEMENTATION_DEFECT, not correctable under the no-new-supervised-teacher-training scope) — CoMM inner validation modality-2 features used the modality-1 PCA transform.**

- `a2s7c_core.py` `load_comm_seed_data()` line 88: `"Z2_val": pf["Z1_train_all"][p_va[:, 1]]` instead of `pf["Z2_train_all"][p_va[:, 1]]`. Modality-2 validation features were transformed with the modality-1 inner-fold PCA basis/mean applied to modality-2 source images.
- Consequence: every A2-S7C CoMM supervised inner selection (2 tasks × 10 seeds × 7 archs = 140 selection records; all 420 outer models per task/seed/arch init seeds) used corrupted inner-validation modality-2 coordinates; CoMM teacher-quality flags and all CoMM FULL/D1–D4 supervised references inherit this defect. The audit's D4 correction fixes the student-side inner validation basis for CoMM D4 selection (as required for appropriate student preprocessing) and records it explicitly; it cannot legally retrain supervised CoMM teachers under this scope. This defect is reported as an unresolved correction requirement for CoMM supervised outputs in the scientific validity report.
- Isolation audit: teacher-target discrepancy from the wrong Z2 validation basis alone reached max absolute 83.009 across 420 CoMM cases; all 420 CoMM cases exceeded 1e-3 in combined coordinate audit.

### 2.2 Historical independent verification coverage gap

- `a2s6b_independent_verification.py` and `a2s7c_independent_verification.py` verified stored artifacts, model rebuilds and representative refits of the saved selected D4 configuration (`D4_ADD_CPU_refit` / `comm_independent_feature_refit_projection_and_d4_recomputation`), but did not replay the D4 inner hyperparameter selection. Therefore the coordinate defect in selection/target generation was not detected by historical verification. This is classified as a verification DESIGN_LIMITATION, and corrected verification now replays selection independently.

### 2.3 Versioned correction (Task 2 implementation)

- New versioned artifacts only: private stage `paper_a-a2s7cr/{a2s6b_v2,a2s7c_v2}` and public-safe `A2S7CR_*` files. Scripts: `a2s7cr_d4_correct.py`, `a2s7cr_core.py`, `a2s7cr_common.py`, `a2s7cr_analyze_a2s6b.py`, `a2s7cr_analyze_a2s7c.py`, `a2s7cr_corrected_a2s7a.py`, `a2s7cr_compare_historical_corrected.py`, `a2s7cr_compare_a2s7a.py`, `a2s7cr_independent_verification.py`.
- Procedure frozen in Section 4 of `A2S7CR_RETROSPECTIVE_AUDIT_FREEZE.md`: recompute D4 inner selection and outer refit for all 480 A2-S6B and 840 A2-S7C cases, unchanged frozen teachers weights, grids (4 lr/wd points), splits, budgets, early stopping (max 240, patience 30, tolerance 1e-12), initialization seeds, capacities, label-free MSE objective and estimands. Teacher targets for inner folds are computed in the outer-fold teacher coordinate system applied to the same raw inner observations/pairs. Student inputs retain inner-fold preprocessing; A2-S7C CoMM inner-validation modality-2 basis is corrected to the inner-fold modality-2 PCA.
- All corrected D4 refits were run on CPU (`torch` deterministic, single thread) so independent zero-production-import CPU replay is exact. Superseded GPU-trained gate-candidate outputs are preserved under `superseded_gpu_gate_v1/`; attempted failures preserved in attempts ledger/logs.
- Teacher exposure/estimand documented: outer teachers and their PCA were fit on outer training data (including the inner-fold observations); corrected D4 targets are frozen teacher logits conditioned on each observation's outer-frame representation, while the D4 student is fit on inner-fold student coordinates. D4 remains label-free; the conditional distillation estimand is unchanged in form and is not a re-supervised retraining of the teacher.

### 2.4 Task 1 parity gate (passed before corrected scoring)

- Independent zero-production-import verifier (`a2s7cr_independent_verification.py`, standalone; imports only stdlib/numpy/scipy/sklearn/torch plus pinned official MultiBench file by path):
  - Reconstructed source observations, splits, outer/inner PCA, teacher models and targets from scratch for representative A2-S6B, A2-S7C A2-S5 and both CoMM tasks. Parity against dumped corrected production-adjacent coordinates/targets: **0.0 max absolute** for all cases (gate threshold 2e-5).
  - Independent corrected D4 selection replay: selected lr/wd/epochs exact, `mean_inner_val_mse` difference 0.0, independent refit outer D4 prediction difference **0.0** (threshold 5e-3).
  - Tamper controls all rejected: observation/pair permutation, single PCA sign flip, all-sign flip, PCA column permutation, orthogonal PCA rotation, sample-index swap, coordinate-mismatch substitution; clean controls passed; label-permutation invariance held for all four cases.
  - Receipt `A2S7CR_INDEPENDENT_GATE_RECEIPT.json` SHA-256 `ec1556835937a7689c3f3c0953eec8fa15199f85a69b74bbf05b4755f1c483e9`: **17/17 checks passed** (`A2S7CR_INDEPENDENT_GATE_VERIFIED`). Gate passed before any corrected scoring/analysis.

## 3. Task 2 — Corrected D4 results and preserved references

- All 480 A2-S6B and 840 A2-S7C corrected D4 selections/refits completed deterministically on CPU (corrected meta/case/weight/pmeta counts exact; hashes consistent). Historical `FULL,D1,D2,D3` arrays and `coef_D3` are bitwise unchanged in all 480/480 and 840/840 cases; supervised teacher outputs untouched. Historical public/private manifests verified preserved (`A2S7CR_PRESERVATION_RECEIPT.json`, status `HISTORICAL_PRESERVED`, 0 changed/missing historical files; 3 private stages exact digests).
- Selection/config changes (`A2S7CR_HISTORICAL_VS_CORRECTED_RECEIPT.json`, `A2S7CR_HISTORICAL_VS_CORRECTED_TABLES.md`):
  - A2-S6B: any config changed 436/480 (lr 40, wd 230, epochs 378); mean inner-val MSE 1.2720 → 0.8531; D4 eval logits changed in 475/480, max abs 9.581, median case max 0.1146.
  - A2-S7C: any config changed 555/840 (lr 7, wd 56, epochs 538); mean inner-val MSE 0.7664 → 0.8354; D4 eval logits changed in 812/840, max abs 16.448, median case max 0.0423.
- Downstream reconstruction:
  - A2-S7C corrected statistical receipt (96 primary cells/72 D4 contrasts/384 strata rows): all 96 D4 cell values changed numerically; 0 primary classification changes; 0 D4-contrast classification changes; global counts unchanged (12/96 strict & practical-both, 0 opposite, 47/96 positive G, 0 negative, D4 7 reductions/3 increases); non-D4 cell/metric/KL differences ≤1e-12; teacher-quality summary identical.
  - A2-S6B corrected statistical receipt: primary D4 L/U support/practical classifications unchanged; D4 gap-contrast classifications revised: d32 reductions vs D1 7→8, vs D3 1→3, D3 increases 1→0; d8 reductions vs D1 5→4, D3 3 unchanged. All 24 D4 contrast row means changed per dim; conditional metric changes recorded.
  - A2-S7A mechanism recomputed with corrected A2-S6B D4 cases: 24/24 checks passed; 152 D4-related rows changed across 8 output families; non-D4 rows max absolute difference 0.0; corrected receipt `A2S7CR_CORRECTED_A2S7A_MECHANISM_RESULTS_RECEIPT.json`; comparison receipt `A2S7CR_A2S7A_D4_REFERENCE_COMPARISON_RECEIPT.json`.
  - Versioned erratum `A2S7CR_D4_CORRECTION_ERRATUM.md` and aggregate tables document historical-versus-corrected values; historical files never overwritten.

## 4. Task 3/4 — Scientific validity, independent verification, regression and resources

- Task 3A–D scientific audited receipts: `A2S7CR_TASK3A_COMM_SYNERGY_RECEIPT.json`, `A2S7CR_TASK3B_CAPACITY_RECEIPT.json`, `A2S7CR_TASK3C_STRATA_RECEIPT.json`, `A2S7CR_TASK3D_PROJECTION_RECEIPT.json`; detailed findings/classifications in `A2S7CR_SCIENTIFIC_VALIDITY_REPORT.md`.
- Independent zero-production-import final verification (`A2S7CR_INDEPENDENT_VERIFICATION_RECEIPT.json`): **26/26 checks passed**, status `A2S7CR_INDEPENDENT_VERIFICATION_VERIFIED`. Includes:
  - Task 1 source parity and corrected selection/prediction gate on representative A2-S6B, A2-S7C A2-S5 and both CoMM cases (max parity 0.0, D4 logit diff 0.0, tamper/permutation/PCA sign/rotation/sample-index/coordinate-mismatch controls all detected, label-permutation invariance);
  - stratified independent D4 model-selection replay of 70 cases across all 4 A2-S6B tasks/dims/architectures and all A2-S7C A2-S5 and CoMM tasks/architectures (4 shards, 70/70 exact lr/wd/epochs/val-MSE and 0.0 D4 logit difference);
  - independent reconstruction of all 96 A2-S7C primary cells, 72 D4 contrasts, 96 KL rows (0 mismatches; max abs mean diff 3.3e-16), and A2-S6B 192 primary D4 rows/48 D4 contrasts (0 mismatches; max abs mean diff 2.2e-16);
  - corrected artifact hash/schema consistency, historical preservation, failure/leakage controls, resource caps and regression receipt.
- Regression suite (`A2S7CR_REGRESSION_SUITE_RECEIPT.json`): `A2S7CR_REGRESSION_SUITE_PASSED`, 171 tests passed, 0 failed/errors (Paper A historical suite 165 + new A2-S7CR audit tests 6).
- Resource accounting (`A2S7CR_RESOURCE_ACCOUNTING_RECEIPT.json`): status `A2S7CR_RESOURCES_WITHIN_CAPS`; CPU ≈3.7/20 core-hours; GPU ≈0.075/6 A6000 GPU-hours (failed early gate only; max 1 concurrent GPU <2); new storage ≈0.384/3 GiB; official reference transfer 0/100 MB; package installs 0. Failed/canceled attempts (including canceled full replay and canceled 4-shard restart) preserved and accounted in attempts ledger.
- Failure record: a wrapper symlink bug accidentally overwrote historical `acmmm/paper_a/receipts/A2S7A_MECHANISM_RESULTS_RECEIPT.json` once during correction of A2-S7A; it was immediately restored byte-for-byte from Git (SHA `a20dad1b26db04350e84d919313f965e9d6d2604cfc74e329838746d3489d2b9`), wrapper fixed to symlink outputs read-only, and frozen manifest verified 0 historical changes. All failed attempts/logs preserved.

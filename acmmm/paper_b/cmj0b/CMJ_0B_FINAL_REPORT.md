# CMJ-0B Final Report — Conventional TTA Problem Qualification and Closeout

**CMJ-0B-C closeout classification:** **`CMJ-0B COMPLETE — PROBLEM QUALIFIED AND IMPLEMENTATION VERIFIED`**

**Frozen progression classification:** **`PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED`**

**Scope and stop:** CMJ-0B is complete for Source-Only, stateless BN-Adapt and Tent-PU on synchronized HMC modalities with the frozen block-online protocol. No CM-JEPA-TTA, SIGReg adaptation, SAR, EATA, READ or ATTA was implemented; no sealed subjects were accessed; no new dataset acquisition or dependency/checkpoint download occurred. Stop for researcher review. Do **not** initiate CMJ-0C, CMJ-0M, CMJ-1 or CM-JEPA-TTA from this closeout.

## 1. Frozen protocol, artifacts and isolation

- **Repository:** `https://github.com/0oJimmyo0/EEG_FMRI`, branch `codex/acmmm-robust-fusion`; CMJ-0B start/prior milestone HEAD `2dc421b59940994ef6d44cbc2a116934c13580ce` (local = remote before closeout commit).
- **Frozen protocol:** `acmmm/paper_b/cmj0b/CMJ_0B_PROTOCOL_FROZEN.json`, SHA-256 `566349863a73064033925e7082444ce1798928b18ab94113b47389cdee4cba71`; all 29 prior decision IDs resolved. Protocol status `FROZEN_RESEARCHER_APPROVED_AMENDMENTS_RESOLVED`; independent protocol verification `19/19 VERIFIED`, failure_count 0 (fresh CMJ-0B-C rerun also `19/19 VERIFIED`).
- **Evaluation config freeze:** `CMJ_0B_EVAL_CONFIG_FROZEN.json`, SHA-256 `7bca74e8480cb7bbb98045ca4ac7b83340e52c2658b53a7d73fe78b51d7d3fa9`, status `FROZEN_BEFORE_DEV_TEST_SCORING`; frozen before any dev_test scoring.
- **Partition manifest:** `acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json` SHA-256 `d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07`; 130 authorized subjects preserved (90 source_train / 20 validation / 20 dev_test; 21 sealed_final_test disallowed).
- **No leakage / isolation:** `dev_test` labels were read only inside the one-shot frozen `evaluate_dev.py` with explicit `allow_dev_test_labels=True`; no dev_test tuning or label use in adaptation; sealed guard rejects sealed IDs; raw HMC data reused read-only. Public Git contains no raw data, individual labels, private predictions, caches, checkpoints, credentials or restricted third-party code.

## 2. Data, preprocessing and source model

- **Preprocessing:** 130 authorized subjects, **117,227 epochs** (`80,698` source_train / `18,242` validation / `18,287` dev_test). Cache signals are normalized float32 `(N, 8, 3000)` HDF5; labels are separate int8 `.npy` files; no labels in signal HDF5. Private cache apparent size `11,245,571,471 B` at completion; all 130 subjects retained, no sealed access. Synthetic preprocessing tests and independent representative raw→cache normalization parity passed in independent replay.
- **Source training:** seeds `2027/2028/2029`; best validation epochs `6/8/6`; best validation primary subject-macro Macro-F1 `0.727716 / 0.740851 / 0.729326`; total training-loop time `852.7 s` (`0.237 GPU-h`); exact parameter count **727,173**; checkpoint hashes frozen in eval config and independently verified. No dev_test access during training/selection.
- **Official reference fidelity:** pinned Tent commit `e9e926a668d85244c66a6d5c006efbd2b82e83e8` private `tent.py` SHA-256 `d854e1f6...`; BN2d→BN1d parity **0.0 max abs difference** for K=1 and K=3; Tent-PU scored logits vs first-forward logits **0.0**; K=1 Tent-PU matches official Tent returned logits **0.0**; K=3 documented `0.0395235` difference from official final-forward return semantics; stateless BN-Adapt parity `<1e-6`. Production unit tests: **18/18 OK** (fresh CMJ-0B-C rerun also **18/18 OK**).

## 3. Validation tuning and one-shot development-test results

**Validation-only tuning:** six candidate LR/step configs from frozen grid learning rates `{1e-4, 3e-4, 1e-3}` × steps `{1, 3}` over clean shuffled and clean chronological validation regimes; criterion mean validation primary subject-macro Macro-F1; tie-break fewer steps then lower LR. Selected configs:

| Seed | Selected config | LR | K | Clean shuffled val F1 | Clean chronological val F1 | Mean selection score |
|---:|---|---:|---:|---:|---:|---:|
| 2027 | `lr0.0001_K1` | 1e-4 | 1 | 0.698987 | 0.276650 | 0.487819 |
| 2028 | `lr0.0001_K1` | 1e-4 | 1 | 0.717561 | 0.294968 | 0.506264 |
| 2029 | `lr0.0003_K1` | 3e-4 | 1 | 0.709156 | 0.291604 | 0.500380 |

**Development test (20 dev_test subjects, 18,287 epochs, block-online 16 epochs = 8 minutes; all final partial blocks retained; primary subject-macro Macro-F1 using subject ground-truth-present classes; mean across 3 seeds):**

### 3.1 Clean regimes

| Regime | Method | Primary subject-macro F1 | Balanced accuracy | Accuracy | N1-F1 | Predicted proportions (W,N1,N2,N3,R) | JS divergence (base2) | Prediction entropy (base2) | Flip vs Source |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| clean_shuffled | Source-Only | **0.746462** | 0.755 | 0.795 | 0.458 | 0.161,0.117,0.401,0.169,0.152 | 0.0009 | 0.5142 | 0.0000 |
| clean_shuffled | BN-Adapt | **0.731864** | 0.757 | 0.768 | 0.425 | 0.147,0.118,0.401,0.186,0.148 | 0.0014 | 0.5891 | 0.1940 |
| clean_shuffled | Tent-PU | **0.733571** | 0.758 | 0.771 | 0.426 | 0.148,0.115,0.402,0.186,0.149 | 0.0014 | 0.5792 | 0.1919 |
| clean_chronological | Source-Only | **0.746462** | 0.755 | 0.795 | 0.458 | 0.161,0.117,0.401,0.169,0.152 | 0.0009 | 0.5142 | 0.0000 |
| clean_chronological | BN-Adapt | **0.306670** | 0.325 | 0.424 | 0.285 | 0.047,0.124,0.745,0.041,0.042 | 0.1304 | 0.9156 | 0.5463 |
| clean_chronological | Tent-PU | **0.304298** | 0.323 | 0.424 | 0.285 | 0.047,0.119,0.755,0.039,0.039 | 0.1355 | 0.8938 | 0.5455 |

True pooled class proportions are approximately `W 0.175, N1 0.115, N2 0.379, N3 0.178, R 0.152`.

### 3.2 Primary contrasts and gate clauses

- **Chronology interactions** (`(F_m,chron - F_source,chron) - (F_m,shuffle - F_source,shuffle)`, participant-clustered PCG64(2030) 10,000-replicate shared-index bootstrap, Bonferroni M=6):
  - BN-Adapt: **−0.4251935669747219**, unadjusted 95% CI `[−0.446397, −0.402244]`, adjusted CI `[−0.452828, −0.393886]`; all 20/20 subjects ≤−0.02; clause **PASS**.
  - Tent-PU: **−0.4292727993853892**, unadjusted 95% CI `[−0.450385, −0.406313]`, adjusted CI `[−0.456934, −0.398164]`; all 20/20 subjects ≤−0.02; clause **PASS**.
- **Primary EEG corruption gains** (method − Source-Only on same corrupted chronological blocks; Bonferroni M=6):
  - `EEG_dropout`: BN-Adapt `+0.154783` adjusted CI `[+0.105914, +0.194711]`; Tent-PU `+0.147538` adjusted CI `[+0.099324, +0.187203]` (no failure; improves over Source-Only).
  - `EEG_noise`: BN-Adapt `−0.123857` adjusted CI `[−0.189917, −0.051376]`; Tent-PU `−0.128248` adjusted CI `[−0.194123, −0.055412]`; both clauses **PASS**.
- **Gate 1 (source competence):** clean chronological Source-Only primary subject-macro Macro-F1 mean across seeds **0.7464623160486519** (per seed `0.7441286578`, `0.7477054850`, `0.7475528053`), threshold `>=0.70`: **PASS**.
- **Gate 2 (implementation checks):** production tests `18/18`, protocol verification `19/19`, independent replay v3 `26/26 VERIFIED`, focused fidelity audit PASS: **PASS**.
- **Gate 3 (failure mechanism):** chronology clause PASS and primary EEG-corruption clause PASS (via EEG_noise); overall gate 3 **PASS**. Frozen mechanism reporting records **chronology** because the chronology clause is checked first; both qualifying clauses passed and secondary corruption conditions are diagnostic only.
- **Final frozen classification:** **`PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED`** (thresholds and conditions unchanged after scoring).

### 3.3 Exploratory natural-saturation slice

Frozen eligibility (any channel full-recording raw clipped fraction >=0.01) yields **3/20** dev_test subjects: `SN018`, `SN098`, `SN111`. This slice is **EXPLORATORY**, never used for progression or exclusion. Full exploratory metrics are in `CMJ_0B_DEV_RESULTS_SUMMARY.json`.

## 4. Focused fidelity audit and verification summary

**Focused fidelity audit report:** `CMJ_0B_FOCUSED_FIDELITY_AUDIT_REPORT.md`.

- Audited production code: `stream_engine.py`, `evaluate_dev.py`, `tta.py`, `model.py`, `metrics.py`, `analyze_dev.py`, plus independent replay assumptions; inspected permutation/block mapping, identity alignment, block accounting, BN1d reduction axes/source stats, stateless BN-Adapt, Tent-PU ownership/reset/timing, isolation across methods/subjects/seeds/regimes, corruption pairing, metrics, bootstrap and gates.
- **No material implementation-fidelity discrepancy found.** Audited empirical/synthetic checks: artifact checks **12/12 pass** and synthetic fixture groups **6/6 pass** (private receipt `.../paper-b/cmj0b/evaluation/cmj0b_c_fidelity_audit_v2.json`). Checks included: per-subject labels matching cache `20/20`; signal lengths matching offsets `20/20`; all final partial blocks accounted for (min 1 / max 15 epochs; blocks unchanged across regimes); Source-Only clean shuffled vs chronological argmax mismatch `0` and max probability difference `2.98e-7`; 1,800 saved subject-metric records independently recomputed with max diff `0.0`; contrast points max diff `0.0`; adjusted bootstrap CI max diff `5.6e-17`; BN1d manual batch mean/variance over axes `(0,2)` with `unbiased=False` max diff `3.6e-7`; BN-Adapt stateless block B after A vs fresh `0.0`; Tent-PU only BN affine trainable (80 tensors), fresh optimizer/state, K=1 scored first forward vs pre-update first forward `0.0`, source state unmodified.
- **Chronology interaction interpretation (empirical vs causal):** The large interaction is an empirical property of the frozen block-online protocol and persisted predictions, not evidence of a label/order/state-isolation bug. All 20/20 subjects show large negative interactions for both methods; chronological BN-Adapt/Tent-PU predictions collapse toward class N2 (~74.5%/75.5% predicted vs ~37.9% true), whereas Source-Only is exactly regime-invariant. Validation tuning independently already showed a large Tent-PU chronological degradation (~0.28–0.29 chronological vs ~0.70–0.72 shuffled). A plausible causal hypothesis is that small chronological batches induce severe BN batch-statistic shift relative to source statistics and coupled entropy-minimization updates; **this causal explanation was not isolated by a new ablation** (no new training/evaluation allowed in closeout), so it remains an unverified hypothesis rather than a verified mechanism claim.
- **Independent replay residual assumptions:** independent replay imports no production CMJ-0B modules and independently recomputes metrics/bootstrap/gates/TTA parity, but it does not re-execute full GPU dev inference and therefore relies on persisted probs/labels/ordering; it also records one config hash as a placeholder and does not hash `analyze_dev.py`/`evaluate_dev.py` in frozen `code_hashes`. The focused audit mitigated the alignment/assumption gap with cache/offset/label checks, Source-Only regime identity, metric/contrast recomputation, and code inspection. Failed replay v1 and audit-harness failed v1 are preserved privately with documented root causes; no production data/methodology/results were altered.

## 5. Verification counts and resource totals

- Production unit tests: **18/18 OK** (fresh CMJ-0B-C rerun).
- Protocol verification: **19/19 VERIFIED**, failure_count 0 (fresh rerun).
- Independent replay v2: **26/26 VERIFIED**, failure_count 0; v3 final closeout replay (Slurm job `15459495`, 1 CPU, 40 s): **26/26 VERIFIED**, failure_count 0.
- Focused fidelity audit v2: **12/12 artifact checks PASS**, **6/6 synthetic fixture groups PASS**; audit-harness failed v1 preserved privately.
- Report JSON files parse (`8/8` in `acmmm/paper_b/cmj0b/`); `git diff --check` clean.
- **Resources:** cumulative CMJ-0B Slurm CPU **2.1944 core-hours** (`7,900 s` across 35 jobs; cap 24.0), GPU **0.99 h** (cap 6.0), derived private storage **11,289,529,625 B** apparent (cap 15,000,000,000 B), new dataset acquisition **0 B**. CMJ-0B-C added one Slurm replay job `15459495` (`42 s` Slurm CPU) plus conservative local CPU accounting (`~40 s`); including local conservative estimate total CPU **2.2056 core-hours**. No GPU, network downloads, new checkpoints or dependencies were added in CMJ-0B-C. Full job/resource details: `CMJ_0B_RESOURCE_CONSUMPTION_RECEIPT.json`.

## 6. Public artifacts and reproducibility pointers

- Frozen protocol and verification: `CMJ_0B_PROTOCOL_FROZEN.json`, `CMJ_0B_PROTOCOL_FREEZE_VERIFICATION.json`.
- Frozen eval config: `CMJ_0B_EVAL_CONFIG_FROZEN.json` (and private copy used for scoring).
- Training/TTA reports: `CMJ_0B_PREPROCESSING_AND_TRAINING_REPORT.md`, `CMJ_0B_SOURCE_TRAINING_SUMMARY.json`, `CMJ_0B_TTA_FIDELITY_REPORT.md`.
- Dev results: `CMJ_0B_VALIDATION_TUNING_AND_DEV_REPORT.md`, `CMJ_0B_DEV_RESULTS_SUMMARY.json`, `CMJ_0B_PER_SUBJECT_RESULTS.csv`, `CMJ_0B_CHRONOLOGY_INTERACTIONS_BY_SUBJECT.csv`.
- Verification: `CMJ_0B_INDEPENDENT_VERIFICATION_REPORT.md`, `CMJ_0B_INDEPENDENT_REPLAY_RECEIPT.json` (v3), `CMJ_0B_FOCUSED_FIDELITY_AUDIT_REPORT.md`, `CMJ_0B_RESOURCE_CONSUMPTION_RECEIPT.json`.
- Code and tests: `stream_engine.py`, `evaluate_dev.py`, `tta.py`, `model.py`, `metrics.py`, `analyze_dev.py`, `independent_replay.py`, `train_source.py`, `tune_validation.py`, `preprocess.py`, `verify_cmj0b_protocol.py`, and `test_cmj0b_*.py`.
- Private artifacts (outside Git): `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/acmmm-data/paper-b/cmj0b/` (`cache/`, `checkpoints/`, `evaluation/`, `receipts/`), including final replay v3 and failed/preserved receipts.

## 7. Limitations and stop

- Block-online protocol uses 16-epoch (8-minute) blocks, final partial blocks retained; this is not strict epoch-online causality.
- All three seeds selected Tent-PU K=1; K=3 official Tent semantics difference is documented/tested.
- Natural-saturation slice has only 3/20 eligible subjects and is exploratory only.
- Empirical findings do not establish an unverified causal mechanism for the chronology interaction beyond what the frozen protocol tests; no post-score methodology changes were made.
- **Stop for researcher review.** Do not start CMJ-0C, CMJ-0M, CMJ-1 or implement CM-JEPA-TTA/SIGReg/SAR/EATA/READ/ATTA until explicitly authorized.

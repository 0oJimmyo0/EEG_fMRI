# CMJ-0B Task 0 — Protocol Recovery and Unresolved Methodological Details

**Stage:** CMJ-0B — Preprocessing Freeze and Conventional TTA Problem Qualification  
**Protocol status:** **DRAFT_NOT_FROZEN_AWAITING_RESEARCHER_APPROVAL** (`acmmm/paper_b/cmj0b/CMJ_0B_PROTOCOL_DRAFT.json`)  
**Execution status:** **No real-data preprocessing, model training, adaptation, or dev_test scoring has been performed.** Per Task 0, unresolved methodological decisions are reported below for researcher approval before any real-data preprocessing or training; no missing decision was invented.

---

## 1. Repository, accepted prior state, and Task 0 integrity verification

- **Repository recovered:** branch `codex/acmmm-robust-fusion`, worktree `/panfs/accrepfs.vampire/data/neurogroup/mingyangjiang/EEGxPlore/eeg-fmri/.work/acmmm-robust-fusion`, clean worktree at expected start HEAD **`abe16cd85ac722065895d7774ffbeee7cd9f7a2f`**; local HEAD equals `origin/refs/heads/codex/acmmm-robust-fusion`.
- **Historical/prior records:** `AGENTS.md`, root `MEMORY.md`, CMJ-0P/0A reports, and Paper B planning records read. **CMJ-0A remains accepted as `DATA AND ENVIRONMENT QUALIFIED`; original CMJ-0P classification `BLOCKED — TECHNICAL ISSUES UNRESOLVED` and all historical results/receipts preserved.**
- **Frozen partition verified:** `acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json` SHA-256 **`d530c490162761aaccf1cd9abd71f9613f639dc1848527a1f9aed5c63e5c9d07`** matches the required hash; payload SHA `936543aa0c3e3d780c2cd7f1923d8ef5198ebf6f426970acc64ec2153a487b94`; counts preserved **90 source_train / 20 validation / 20 dev_test / 21 sealed_final_test**; all 130 authorized subjects retained with no exclusion.
- **Sealed guard verified:** `SealedGuard` initializes with 130 authorized subjects, 21 sealed subjects, 390 authorized files; `test_sealed_guard.py` fresh run **6/6 pass**; `replay_partition.py` fresh run **17/17 VERIFIED**, failure_count 0.
- **Private raw data verified on Slurm job `15457774`:** `replay_cmj0a_independent.py` (no production imports) independently checked all **390/390** authorized raw files against official `SHA256SUMS.txt`, exact raw allowlist, zero missing/extra/partial files, zero sealed paths/subjects, synthetic fixtures, all-130 headers/annotations, source-train mapping, representative MNE/signal QA, environment and resource receipt checks: **`status=VERIFIED`, 26/26 checks, failure_count=0**, raw files 390, sealed subjects 21. Receipt: private `.../paper-b/cmj0b/receipts/task0_raw_guard_integrity_v1.json`. Raw root bytes `14,425,265,765 B`; no raw-data duplication or new acquisition.
- **Official references inspected:** HMC v1.1 documentation/contract (`https://physionet.org/content/hmc-sleep-staging/1.1/`, DOI `10.13026/t79q-fr32`, CC BY 4.0) and pinned Tent commit **`e9e926a668d85244c66a6d5c006efbd2b82e83e8`** (`https://github.com/DequanWang/tent/tree/e9e926a668d85244c66a6d5c006efbd2b82e83e8`). Persistent private Tent files hash-verified: `tent.py` `d854e1f6...` (`4,403 B`), `norm.py` `2e7cff9f...` (`2,159 B`), `README.md` `61ab2670...` (`6,561 B`). Tent reference uses mean softmax entropy, BatchNorm2d affine weight/bias only, forced batch stats (`track_running_stats=False`, running stats `None`), source-checkpoint model+optimizer reset, `steps=1`/`episodic=False` example defaults; CMJ-0B explicitly adapts BatchNorm2d selection to **BatchNorm1d** and requires `<1e-6` parity on deterministic CPU fixtures.

---

## 2. What is already fixed in the CMJ-0B specification

The machine-readable draft records the fixed requirements verbatim elsewhere in this report's companion JSON, including:

- **Data/preprocessing core:** 256 Hz native, physical `uV`, preserve EEG[4], EOG[2], EMG[1], ECG[1]; 30-s epochs from EDF+ stage onsets; W/N1/N2/N3/R; lights-marker duration metadata only; fourth-order Butterworth SOS zero-phase per completed epoch with EEG/EOG 0.3–35 Hz, ECG 0.5–40 Hz, EMG 10–45 Hz; anti-aliased polyphase 256→100 Hz giving 3,000 samples/channel/epoch; per-channel median/IQR fit exclusively on filtered/resampled `source_train`; `(x - median)/max(IQR,1e-6)` clipped `[-20,20]`; no target recording normalization, future-epoch filtering, target-derived stats, channel masking, imputation, subject exclusion, or anomaly-specific repair in the primary baseline; preserve saturation/artifact indicators separately; float32 HDF5 caches with provenance/hashes/guards and dev_test label isolation; synthetic checks before real execution.
- **Model family and training contract:** lightweight four-branch 1D residual CNN with separate EEG/EOG/EMG/ECG encoders using Conv1d/BatchNorm1d/ReLU, each 128-d, lightweight gated fusion and linear 5-class classifier; standard unweighted cross-entropy; seeds `{2027, 2028, 2029}`; train only on 90 `source_train`; select checkpoint only by validation subject-macro Macro-F1; no dev_test performance for architecture/training selection; report Macro-F1, balanced accuracy, accuracy, per-class F1, N1-F1, parameter count, training cost; required ownership/shape/gradient/load/reproducibility/isolation checks.
- **Allowed methods:** only Source-Only, BN-Adapt (target-block BN stats, no parameter optimization), Tent (entropy minimization, BN affine parameters only). CM-JEPA-TTA, SIGReg adaptation, SAR, EATA, READ, ATTA are forbidden.
- **Adaptation core:** identical block-online inputs/timing across methods; reset source model/optimizer at every subject boundary; Tent pre-update logits for scoring with update affecting subsequent predictions; multi-step semantics explicitly verified; no labels in adaptation; non-BN parameters frozen; stochastic layers disabled during adaptation; BatchNorm2d→BatchNorm1d compatibility change documented and verified with max abs difference `<1e-6` on deterministic CPU fixtures.
- **Streams/regimes/block contract:** fixed blocks of 16 completed epochs (8 minutes observed data/block; do not claim strict epoch-online causality); Regime A clean shuffled within-subject permutation preserving epoch identities with continual within-subject adaptation/reset between subjects; Regime B clean chronological with identical block/update/reset policy; Regime C chronological single-modality corruption of EEG/EOG/EMG/ECG separately, modality dropout and additive noise separately, identical corrupted inputs to every method, no corruption-specific tuning.
- **Validation tuning/gates/metrics core:** Tent LR grid `{1e-4, 3e-4, 1e-3}`, steps `{1, 3}`, one config per source seed selected by mean validation subject-macro Macro-F1 across clean shuffled+chronological, tie-break fewer steps then lower LR; settings/checkpoint hashes frozen before dev_test; evaluate once on 20 dev_test × three seeds; report listed metrics, paired gains, chronological interaction formula, corruption-specific gains, class distributions, adaptation stability, exploratory natural-saturation slice restricted to eligible dev_test subjects; paired seed averages within participant, 10,000 participant-clustered bootstrap replicates, fixed bootstrap seed, multiplicity control, explicit five-class absent-class convention; gates 1–3 thresholds (`≥0.70`, mandatory implementation checks, ≤−0.02 with adjusted CIs excluding zero either chronology both methods or same prespecified corruption condition both methods) immutable.

---

## 3. Unresolved methodological details requiring researcher approval

The following are **not specified** in the CMJ-0B description/approved research plan and must be supplied or approved by the researcher before the protocol can be frozen or any real-data preprocessing/training can run. No defaults were fabricated. Machine-readable entries are in `CMJ_0B_PROTOCOL_DRAFT.json` under `unresolved_researcher_decisions`.

### A. Architecture (exact dimensions/fusion/parameter count missing)
1. **ARCH-01 Branch layer dimensions:** exact Conv1d channels, kernel sizes, number of residual blocks, strides/dilation, padding, residual skip topology, pooling, and projection to 128-d.
2. **ARCH-02 Initialization/normalization/dropout:** weight initialization, BatchNorm1d eps/momentum/affine, ReLU placement, pooling, presence/disable semantics of any stochastic training layers.
3. **ARCH-03 Gated fusion equations:** exact gate inputs/parameters, linear/MLP form, activation/temperature, per-subject vs per-block/per-epoch gating, fused representation dimension, combination method.
4. **ARCH-04 Classifier/parameter count:** linear classifier input dimension, bias, and exact parameter count after final branch/fusion definitions.

### B. Training hyperparameters/optimizer/schedule/seed semantics
5. **TRAIN-01 Optimizer/regularization:** optimizer choice, betas/momentum, weight decay, gradient clipping, precision/AMP policy.
6. **TRAIN-02 Batch size/epochs:** batch size, epoch/step budget, shuffling/subject-balancing policy.
7. **TRAIN-03 LR/schedule/early stopping:** initial LR, scheduler/warmup/decay, early-stopping metric/patience/min-delta, best-checkpoint restore, tie-break for equal validation subject-macro Macro-F1.
8. **TRAIN-04 Seed/determinism:** Python/NumPy/torch/cuDNN/dataloader seed and deterministic-algorithm policy; GPU bitwise reproducibility vs deterministic CPU reference parity requirement.

### C. Preprocessing edge cases/cache schema
9. **PREP-01 Butterworth SOS edge settings:** exact SciPy `butter`/`sosfiltfilt` parameters (`padtype`, `padlen`/default, axis, dtype), handling of constant/saturated/short epochs.
10. **PREP-02 Polyphase resampling:** exact `resample_poly` window/design/padtype/edge-transient settings for 256→100 Hz (25/64).
11. **PREP-03 Authoritative epoch onset/bounds:** exact EDF+ TAL stage selection, non-integer sample onset alignment, duplicate/overlap handling, recording-boundary behavior, and cross-check policy against `sleepscoring.txt` (with lights-marker duration excluded as epoch duration).
12. **PREP-04 Source median/IQR:** global sample-pooled vs subject-equal channel statistics, percentile/IQR interpolation convention, accumulation precision, and inclusion/exclusion of artifact/saturated samples in source fit.
13. **PREP-05 Artifact/saturation indicator schema:** exact diagnostic indicators (clipping/jump/constant/flat thresholds/fields) and per-epoch/channel HDF5 storage without affecting primary input.
14. **PREP-06 HDF5 cache layout/access guards:** dataset hierarchy/shapes/dtypes/compression/chunking/attributes/provenance fields, source-stat storage, label-isolation/access-guard design for dev_test.

### D. Adaptation semantics / block timing
15. **ADAPT-01 Final partial block:** deterministic policy when epoch count is not divisible by 16 (drop, pad, score-without-update, or update on partial block).
16. **ADAPT-02 BN-Adapt semantics:** exact BN layers using target-block stats, per-block vs running stats, fusion BN handling, prediction timing relative to stat computation, reset behavior.
17. **ADAPT-03 Tent multi-step timing/order:** exact loop for steps `{1,3}`—which pre-update logits are scored, update order within a block, loss averaging across block epochs, and how updated parameters affect subsequent blocks.
18. **ADAPT-04 Tent compatibility/reset:** approval of BatchNorm2d→BatchNorm1d mapping, optimizer instantiation/reset state per subject boundary, and source BN running-stat freeze/restore semantics.

### E. Regimes and corruption operators (severity/insertion/seeds missing)
19. **REGIME-01 Shuffled permutation:** deterministic within-subject RNG algorithm/seed/domain, whether permutation precedes 16-epoch block formation, and preservation of original epoch identities in predictions.
20. **CORR-01 Modality dropout:** zero-fill vs other replacement, affected channels per modality (EEG 4/EOG 2/EMG 1/ECG 1), per-epoch/block/recording persistence, and chronological insertion point.
21. **CORR-02 Additive noise:** distribution, absolute scale/SNR definition (uV vs normalized), clipping/range policy, whether corruption occurs before/after preprocessing/source normalization, insertion/persistence policy.
22. **CORR-03 Severity/onset/seeds:** exact severity levels, chronological insertion point(s), corruption RNG seed law, and paired-corruption realizations across methods and seeds.
23. **CORR-04 Prespecified qualifying corruption condition/multiplicity family:** which corruption condition(s) and contrast family define gate-3 corruption mechanism and how corruption-specific paired gains are computed.

### F. Metrics/inference/multiplicity/diagnostics/gates
24. **METRIC-01 Subject-macro Macro-F1/absent classes:** per-subject epoch aggregation, fixed five-class absent-class F1 convention (`0` vs excluded), balanced-accuracy convention, N1-F1 definition.
25. **METRIC-02 Bootstrap details:** frozen bootstrap seed, participant-clustered resampling scheme, seed-averaging order, CI method (percentile/BCa/two-sided), constant-stratum handling.
26. **METRIC-03 Multiplicity control:** method (e.g. Holm/Bonferroni/max-T), exact prespecified contrast family and family size, alpha, direction/two-sided rule.
27. **METRIC-04 Stability/class-distribution diagnostics:** definitions/reporting for prediction class distributions, entropy/flip-rate/confidence/calibration or other stability metrics.
28. **DIAG-01 Natural-saturation exploratory slice:** eligibility criteria using frozen QA indicators/thresholds and exploratory analysis/reporting convention.
29. **GATE-01 Source-Only clean metric scope:** whether gate-1 clean subject-macro Macro-F1 is computed once from clean evaluation stream or averaged across clean shuffled and chronological passes, and exact seed-average definition.

---

## 4. Resource/pre-execution status and preliminary feasibility note

- **CMJ-0B current actuals:** only Task 0 recovery/protocol analysis and Slurm raw-integrity check executed. Job `15457774` (`batch`, 4 CPUs) wall `3:00.24`, user `53.19 s`, sys `27.42 s`, peak RSS `1,022,820 KB`, Slurm CPUTime `12:12 = 0.2033 CPU-coreh`; GPU `0`; network `0 B`; no new dataset acquisition; new derived files only small public-safe protocol report/JSON and private integrity receipt; raw data reused read-only.
- **Caps for full CMJ-0B:** CPU ≤16 CPU-core-hours, GPU ≤2.0 aggregate GPU-hours, new derived storage ≤15 GB, no new dataset acquisition; existing raw files read-only; persistent private artifacts required. PANFS currently 5.8 P total / 1.9 P free; no per-user quota command output; exact derived-cache size depends on unresolved HDF5 layout/compression but raw data are not duplicated.
- **Preliminary cost warning:** full validation Tent tuning (3 seeds × {LR 1e-4,3e-4,1e-3} × steps {1,3} × clean shuffled/chronological regimes over 20 validation subjects) plus dev_test evaluation across all methods/regimes/corruption conditions must fit **2.0 GPU-hours**; without frozen architecture/block timing/conditions the exact cost cannot be finalized and may approach or exceed the cap. Coverage/seeds/tuning grid must not be silently reduced; researcher should confirm budget/implementation efficiency expectations when approving protocol details.

---

## 5. Stop state

**Task 0 incomplete until researcher approval of the unresolved methodological decisions; real-data preprocessing and training are intentionally not started.** The machine-readable draft `CMJ_0B_PROTOCOL_DRAFT.json` is not frozen and must not be used to launch Task 1. Historical partitions, raw files, CMJ-0P/0A receipts and classifications remain preserved unchanged. No sealed-subject access, CM-JEPA-TTA/SIGReg/SAR/EATA/READ/ATTA implementation, source training, TTA evaluation, or dev_test scoring occurred.

# CMJ-0C3-H-E Final Report — Intervention Headroom Diagnostics

**Completion classification:** **`CMJ-0C3-H-E COMPLETE — HEADROOM DIAGNOSTICS VERIFIED`**

- **Stage:** CMJ-0C3-H-E — Intervention Headroom Diagnostic Execution
- **Recovery start HEAD / verified remote:** `5dc10c9033e3d92ad67d4b1b5fbaaf844ab9e764` (`codex/acmmm-robust-fusion`)
- **Frozen protocol lineage:** original V1 `CMJ_0C3H_PROTOCOL_FROZEN.json` SHA-256 `25a10688e4e66d4103407317422142c823bde17e0f814fca211e955807415b7d` (preserved unchanged) -> amended V2 `3ff5f604c2e069ffa180417357cd4f26a51dc97bde4eb2df21dcc3eff136dd33` -> re-frozen V2.1 `CMJ_0C3H_PROTOCOL_FROZEN_V2_1.json` SHA-256 `8e8c2e46022aa8057a759a60d352a56414e4dee089263f9d4b4ba6fa1647ef07` (documented pre-analysis implementation correctness fix only; no scientific methodology change).
- **Protocol freeze verification V2.1:** VERIFIED_PROTOCOL_FROZEN_BEFORE_ACTION_LOGIT_SCORING — **14/14 checks passed** (`CMJ_0C3H_PROTOCOL_FREEZE_VERIFICATION_V2_1.json`).
- **Amendment verification:** VERIFIED_AMENDMENT_V2_FROZEN_BEFORE_RERUN — **9/9 checks passed** (`CMJ_0C3H_PROTOCOL_AMENDMENT_VERIFICATION.json`).
- **Headroom classification (frozen rule):** **`ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED`**
- **One-line scientific conclusion:** Under the frozen protocol, no deployable practical headroom was qualified: H1, H2 and diagnostic H3 all failed their pre-specified ≥0.03 F1 / CI-lower>0 gates, H4 clean preservation passed, and only the strictly non-deployable pointwise label-informed CE oracle qualified. This is a negative diagnostic result for practical method development, not a negative engineering result.

## 1. Approved amendments and verification results

### Amendment A — Historical numerical parity
- Replaced the original max-abs-only historical CPU-vs-GPU criterion with `np.allclose(cpu_logits, historical_gpu_logits, atol=1e-5, rtol=1e-6, equal_nan=False)` plus global max-abs ≤ `3e-5`, exact argmax parity, identical shapes/ordering, all logits finite, per-group max/mean/percentile errors, normalized tolerance violation counts and independent numerical root-cause verification. Applied exclusively to historical CPU-vs-GPU comparisons; all other tolerances unchanged.
- **Independent root-cause verification** (`CMJ_0C3H_PARITY_ROOT_CAUSE_VERIFICATION.json`, SHA-256 `7055212affe205f2ca1f837ed9a61b80afeeaf9027b27c79baffd86a452f474f`): **`VERIFIED_CPU_FP32_ROUNDING_EXPLANATION`** (5/5 checks). Saved logits are float32 (GPU-forward). Independent CPU float32 recomputation: `allclose=True`, max-abs `1.1444091796875e-05`, mean-abs `4.708446552497325e-07`, argmax mismatch `0`, normalized violations `0`. Mathematically exact CPU float64 vs saved: `allclose=True`, max-abs `1.4901919762166926e-05`, mean-abs `7.25640690995078e-07`, argmax mismatch `0`. CPU fp32 vs CPU fp64 allclose max-abs `1.5019771254287662e-05`. All 27 stream/seed groups pass with 0 argmax mismatches; negative controls (wrong seed / epoch shift) differ grossly (max-abs `9.4204` / `20.0078`). Failed root-cause attempts V1/V2 preserved unchanged.
- **Label-free action computation / frozen logits:** CPU-only rerun completed 25 actions × 9 streams × 3 seeds × 18,242 epochs. Action logits frozen **before** validation labels were opened: `CMJ_0C3H_ACTION_LOGITS_FREEZE_RECEIPT.json` SHA-256 `af0f844735b871353ba05d72e28b36578f4dee6731d5af3f61011e7a0d31d2a8`, status `ACTION_LOGITS_FROZEN_BEFORE_LABELS`, file SHA-256 `82e0ccfd9b8dc43b8f4c63c03d12ecca330737545d2f6ee3f0e206fcdf846e21` (`246267128` B, shape `[25, 9, 3, 18242, 5]`), `labels_loaded_during_action_scoring=False`, `validation_labels_file_opened=False`, `dev_test_or_sealed_accessed=False`.
- **Historical parity after rerun:** **14/14 groups passed**; global max-abs `1.1444091796875e-05`, global max normalized error `0.6040112165248975`, total normalized tolerance violations `0`, total argmax mismatch `0`, all finite `True`, shapes/ordering identical `True`. Per-group max-abs range `9.5367431640625e-06`–`1.1444091796875e-05`; per-group mean/percentile fields recorded in the receipt.
- **Interpolation endpoints:** 216 checks on deterministic probe indices; max-abs `5.7220458984375e-06`, argmax mismatch `0`, passed `True` (α=0 identity Source-Only; α=1 identity full replacement).
- **Fixtures / provenance / profile:** core tests **8/8 PASSED** (`CMJ_0C3H_CORE_TESTS_RECEIPT_V2.json`); provenance re-verified 3/3 checkpoints, 16/16 models/calibrations, 12/12 private features, 6/6 score outputs, 2/2 fit metadata; cumulative workload profile V2 `PROFILE_VERIFIED_WITHIN_80PCT_CAPS` — projected cumulative CPU `0.078378` core-h (31.35% of 0.25 cap), private storage `517594654` B (51.76% of 1 GB cap), public projected `1500000` B (75.00% of 2 MB cap), GPU 0, acquisition 0.

### Amendment B — Private storage
- Cumulative additional private storage cap increased from `500,000,000 B` to `1,000,000,000 B`; 80% threshold revised to `800,000,000 B`; all other resource limits unchanged. Failed arrays/logs/original protocol hashes/receipts preserved unchanged; no compression or deletion performed.
- Filesystem capacity/quota check: repo and private root are on the same `panfs` filesystem with >`2.02e15` B available (no quota violation reported; project quota tooling unavailable/returned no limit). Private temporary peak was the final cumulative private footprint because action logits were written directly to the frozen target path with no duplicate temporary copies.

## 2. Documented pre-analysis implementation fix (V2.1)

- The first two analyzer attempts failed before producing any analysis outputs: v1 failed on a private path-convention mismatch (frozen logits relocated byte-identically to the receipt-declared path; hash unchanged); v2 failed on a NumPy advanced-index broadcast bug in interior CFFA (`F[interior_idx, sti, sdi, mask]`). The same indexing bug existed in independent replay and was fixed identically.
- The fix (`F[interior_idx, sti, sdi][:, mask]`, i.e., intended 12 interior actions over 19 training participants) is an implementation-correctness fix only; no methodology, action space, oracle, selection criterion or gate changed. Action logits had already been frozen label-free before these failures and were preserved unchanged under their original V2-bound receipt. Failed logs and failed runs receipt (`CMJ_0C3H_ANALYZER_FAILED_RUNS_RECEIPT.json`) are preserved; V2.1 protocol freeze verification 14/14 passed.

## 3. Frozen scientific gates H1–H4 and classification

| Gate | Definition (abbreviated) | Result | Pass? |
|---|---|---|---|
| **H1** | CFFA fixed-action selection F1 gain ≥0.03 over quality-guided ridge; equal-weight 8 corruptions; paired 95% CI lower >0 | **0.001838 [-0.000447, 0.004290]** | **FAIL** |
| **H2** | Cross-fitted interior interpolation gain ≥0.03 over max(Source-Only, full_replace endpoint); equal-weight 8 corruptions; CI lower >0 | **-0.017869 [-0.022832, -0.012843]** | **FAIL** |
| **H3** | Stream-global Macro-F1 label oracle F1 gain ≥0.03 over CFFA; diagnostic only; CI lower >0 | **0.002005 [0.001366, 0.002746]** | **FAIL** |
| **H4** | Clean preservation deficit ≤0.01 for quality-guided ridge AND CFFA | quality deficit **-0.000185 [-0.002110, 0.001450]**; CFFA deficit **-0.010958 [-0.024643, 0.000972]** | **PASS** |

- **H1 per-condition gains (CFFA − quality ridge):** EEG_dropout `0.0000`, EOG_dropout `0.0000`, EMG_dropout `0.0002`, ECG_dropout `-0.0033`, EEG_noise `0.0064`, EOG_noise `0.0022`, EMG_noise `0.0138`, ECG_noise `-0.0047`; clean CFFA − quality `0.010773 [-0.000706, 0.024159]`. CFFA vs Source-Only aggregate gain `0.191135 [0.173547, 0.207592]` (mostly adaptation from Source-Only collapse; quality-guided ridge already captures this).
- **H2 per-condition gains (interior − max endpoints):** `EEG_dropout -0.0327, EOG_dropout -0.0298, EMG_dropout -0.0151, ECG_dropout -0.0121, EEG_noise 0.0028, EOG_noise -0.0292, EMG_noise -0.0164, ECG_noise -0.0105`; clean `-0.009642 [-0.014589, -0.005233]`. Relative to Source-Only the interior actions gain `0.181308 [0.168815, 0.193360]`, but relative to the full-replacement endpoint they lose `-0.009855 [-0.016167, -0.003060]`. Interpretation: task-utility difference only, not evidence of private-information preservation.
- **H3 diagnostics:** Macro-F1 stream oracle vs CFFA `0.002005 [0.001366, 0.002746]`; vs quality-guided ridge `0.003844 [0.001648, 0.006368]`; CE stream oracle vs CFFA `0.000888 [-0.000572, 0.002395]`; CE stream oracle vs quality ridge `0.002726 [0.000187, 0.005451]`. CE-stream vs Macro-F1-stream oracle action disagreement: `9/27` stream-seed selections.
- **Same-cohort bootstrap distinction (H3 diagnostic):** Macro-F1 oracle gain vs CFFA fixed-selected-action `0.002005 [0.001366, 0.002746]` vs selection-recomputed bootstrap mean `0.002984` CI `[0.001896, 0.005518]`; CE oracle fixed-selected-action gain vs CFFA `0.000888 [-0.000572, 0.002395]` vs selection-recomputed mean `0.001007`.
- **Pointwise CE oracle (strictly diagnostic, non-deployable):** aggregate gain vs quality-guided ridge **`0.167973 [0.153874, 0.183208]`**, qualifies `True` under the frozen diagnostic rule; per-condition gains: `EEG_dropout 0.1861, EOG_dropout 0.1507, EMG_dropout 0.1444, ECG_dropout 0.1465, EEG_noise 0.2110, EOG_noise 0.1770, EMG_noise 0.1755, ECG_noise 0.1525`; vs Source-Only `0.357269 [0.343461, 0.369829]`. It uses per-epoch validation labels for action selection and is not deployable adaptation evidence; pointwise label-oracle gains alone cannot qualify practical method development.
- **Classification:** because H1/H2/H3 all fail, H4 passes, and only the pointwise CE diagnostic oracle qualifies, the frozen classification is **`ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED`**.

## 4. All-condition results

### Key fixed controls and reference/oracle arms (primary Macro-F1, participant-equal seed-averaged)

| Stream | Source-Only | Quality-guided ridge | Corruption-oracle ridge | Stream Macro-F1 oracle | Stream CE oracle |
|---|---:|---:|---:|---:|---:|
| clean | 0.7326 | 0.7328 | 0.7326 | 0.7464 | 0.7459 |
| EEG_dropout | 0.0660 | 0.6547 | 0.6547 | 0.6547 | 0.6547 |
| EOG_dropout | 0.3649 | 0.6920 | 0.6920 | 0.6920 | 0.6909 |
| EMG_dropout | 0.6590 | 0.7261 | 0.7263 | 0.7263 | 0.7244 |
| ECG_dropout | 0.7346 | 0.7428 | 0.7428 | 0.7445 | 0.7428 |
| EEG_noise | 0.3726 | 0.6547 | 0.6547 | 0.6612 | 0.6584 |
| EOG_noise | 0.5292 | 0.6898 | 0.6920 | 0.6920 | 0.6920 |
| EMG_noise | 0.7215 | 0.7210 | 0.7263 | 0.7393 | 0.7378 |
| ECG_noise | 0.6601 | 0.7410 | 0.7428 | 0.7430 | 0.7428 |

- Other fixed controls (mean CE nats and primary F1 per stream) are in `CMJ_0C3H_VALIDATION_RESULTS.json`; full 25-action × 9-stream table with bootstrap CIs, accuracy, balanced accuracy, per-class F1, predicted class proportions and collapse flags is in `CMJ_0C3H_VALIDATION_RESULTS.json` and `CMJ_0C3H_VALIDATION_RESULTS_TABLE.csv`.
- **CFFA / interior / pointwise deltas per stream** (CFFA − quality ridge; interior − max endpoints; pointwise CE oracle − quality ridge):
  - clean: CFFA Δ `0.0108`; interior Δ `-0.0096`; pointwise Δ `n/a (clean reported via other clean diagnostics)`
  - EEG_dropout: CFFA Δ `0.0000`; interior Δ `-0.0327`; pointwise Δ `0.1861`
  - EOG_dropout: CFFA Δ `0.0000`; interior Δ `-0.0298`; pointwise Δ `0.1507`
  - EMG_dropout: CFFA Δ `0.0002`; interior Δ `-0.0151`; pointwise Δ `0.1444`
  - ECG_dropout: CFFA Δ `-0.0033`; interior Δ `-0.0121`; pointwise Δ `0.1465`
  - EEG_noise: CFFA Δ `0.0064`; interior Δ `0.0028`; pointwise Δ `0.2110`
  - EOG_noise: CFFA Δ `0.0022`; interior Δ `-0.0292`; pointwise Δ `0.1770`
  - EMG_noise: CFFA Δ `0.0138`; interior Δ `-0.0164`; pointwise Δ `0.1755`
  - ECG_noise: CFFA Δ `-0.0047`; interior Δ `-0.0105`; pointwise Δ `0.1525`

### True-corruption-target partial replacement α curves (primary F1, mean across seeds)

| Stream | α=0.00 | α=0.25 | α=0.50 | α=0.75 | α=1.00 |
|---|---:|---:|---:|---:|---:|
| EEG_dropout | 0.0660 | 0.1401 | 0.3921 | 0.6220 | 0.6547 |
| EOG_dropout | 0.3649 | 0.4619 | 0.5746 | 0.6623 | 0.6920 |
| EMG_dropout | 0.6590 | 0.6868 | 0.7047 | 0.7193 | 0.7263 |
| ECG_dropout | 0.7346 | 0.7394 | 0.7431 | 0.7440 | 0.7428 |
| EEG_noise | 0.3726 | 0.5365 | 0.6313 | 0.6584 | 0.6547 |
| EOG_noise | 0.5292 | 0.5778 | 0.6289 | 0.6809 | 0.6920 |
| EMG_noise | 0.7215 | 0.7244 | 0.7279 | 0.7280 | 0.7263 |
| ECG_noise | 0.6601 | 0.6962 | 0.7238 | 0.7391 | 0.7428 |

### Action-space sensitivity (mean corrupted F1; full 25-action table in JSON/CSV)

| Family | Best action (mean corrupted F1) | Worst action (mean corrupted F1) |
|---|---|---|
| source_only | source_only (0.5135) | source_only (0.5135) |
| mask | mask__ECG (0.5165) | mask__EEG (0.4049) |
| full_replace | full_replace__ECG (0.5075) | full_replace__EMG (0.4886) |
| partial_a025 | partial__EOG__a025 (0.5192) | partial__EMG__a025 (0.5132) |
| partial_a050 | partial__EEG__a050 (0.5245) | partial__EMG__a050 (0.5091) |
| partial_a075 | partial__EEG__a075 (0.5226) | partial__EMG__a075 (0.5005) |
| mean_impute | mean_impute__ECG (0.5241) | mean_impute__EEG (0.2957) |

- Clean-action sensitivity range: best `partial__ECG__a050` F1 `0.7459`, worst `mean_impute__EEG` F1 `0.3672`; clean Source-Only F1 `0.732631`, quality-guided ridge `0.732815`, CFFA `0.743588`.
- **Collapse diagnostics:** majority-class collapse flags (max predicted class proportion ≥0.50) occurred only in: EEG_dropout: mean_imputation_oracle, mean_imputation_quality_guided, source_only; EOG_dropout: source_only; EEG_noise: mean_imputation_oracle, mean_imputation_quality_guided. Quality-guided ridge showed no majority-class collapse on any stream. Full per-class F1 and predicted-class proportions for all 25 actions are recorded in the public JSON/CSV.
- **Attribution/intervention disagreement** (policy localization and clean false-positive rate; correct localization across 8 corruptions):
  - Clean false-positive rate: quality `0.0757`, residual_ridge `0.0944`, residual_mlp `0.0886`.
  - Quality policy cleanly localizes dropout/noise streams (correct localization ≥0.966; EMG_noise trigger rate `0.0927`) while residual policies miss many corruption events (e.g., residual_ridge EMG_dropout missed `0.7628`, ECG_dropout missed `0.8854`, EMG_noise missed `0.9018`). Policy-guided action composition exactly matched saved historical guided arms (`max_abs_primary_f1_difference = 0.0` for all three policies).
- **Historical CMJ-0C2 controls preserved:** P PASS, R PASS, D PASS; L FAIL, E FAIL, S FAIL unchanged; no dev_test/sealed access, no refitting, no new feature extraction, no ridge-grid expansion, no online adaptation/SIGReg/CMJ-0C3-E/CMJ-0M/CMJ-1.

## 5. Limitations

- Validation-only: 20 held-out participants / 18,242 epochs; exploratory participant-paired percentile bootstrap CIs (10,000 replicates, PCG64 seed 2030); no confirmatory multiplicity claims.
- Label-informed oracles (pointwise CE, stream-global CE, stream-global Macro-F1, cross-fitted action selection) use validation labels; all are strictly diagnostic, non-deployable, may overfit and are not theoretical upper bounds or deployable adaptation evidence.
- Leave-one-participant-out folds overlap heavily (any two folds share 18/20 participants); fixed-selected-action bootstrap does not remove fold-selection dependence and may understate selection uncertainty; selection-recomputed bootstrap results are reported separately for same-cohort oracle statistics.
- Interior interpolation gains are task-utility primary-F1 differences, not proof of private-information preservation; linear raw-latent blending may be off-manifold.
- Corruption-oracle fixed actions use the known synthetic corruption target modality (not class labels) and are non-deployable; clean-latent replacement is diagnostic and not a theoretical upper bound.
- Ridge-grid expansion deferred; no refitting occurred.

## 6. Independent replay receipt

- **Receipt:** `CMJ_0C3H_INDEPENDENT_REPLAY_RECEIPT.json` SHA-256 `7c4fe0932072d736d9658088cf7ab1971cf83d8e5016f6dd5a777615ca7c48d5`; status **`VERIFIED`**, **22/22 checks passed**, failure_count **0**, `no_production_modules_imported=True`, `labels_loaded_only_after_freeze_verification=True`, `dev_test_or_sealed_accessed=False`.
- Replay independently verified provenance/amended protocol, historical numerical parity under the amended criterion (including per-group max/mean/percentiles/violations), action semantics and interpolation endpoints, label isolation/frozen-logit integrity, oracle optimization, cross-fitted selection, metrics/bootstrap/H1–H4 decisions, resource accounting and public-safety checks, plus binding of the independent root-cause receipt. Private replay receipt also preserved under private `receipts/independent_replay_receipt_v1.json`.

## 7. Cumulative resource actuals

- **CPU:** recovery Slurm jobs total `178.542` CPU-seconds = `0.049595` core-hours (14 jobs, all listed in `CMJ_0C3H_RESOURCE_CONSUMPTION_RECEIPT.json`, including failed/retried attempts); plus blocker-preserved pre-recovery failed-compute/preparation conservative bound `0.01` core-h and lightweight local verification conservative `0.005` core-h -> **cumulative conservative `0.064595` core-hours** (**25.84%** of 0.25 cap; below 80% threshold 0.20). Single CPU process/thread per job, CPU-only, Slurm batch allocation; no GPU.
- **GPU:** `0` h (cap 0).
- **Dataset/network acquisition:** `0` B (cap 0); only existing frozen checkpoints/embeddings/labels read.
- **Private storage:** current cumulative private root `492682204` B (includes preserved failed parity array/logs `246,277,779` B, frozen action logits `246,267,128` B, private analysis/receipts/logs) = **49.27%** of `1,000,000,000 B` cap and **61.59%** of the 80% threshold `800,000,000 B`; no temp duplicates left.
- **Public artifacts:** final `acmmm/paper_b/cmj0c3h/` footprint `1758523` B after all closeout artifacts (cap `2,000,000 B`; pre-run projected cumulative `1,500,000 B` at 75%). Actual public output landed above the 80% advisory threshold (`>1.6 MB`) because the detailed public results JSON is `1,041,932 B`, but remains below the `2,000,000 B` cap; no cap increase or coverage reduction was made.
- **Peak RSS:** max Slurm job RSS `1460000` KB (root-cause/action/replay jobs; single-process CPU jobs).

## 8. Artifact hashes

- `CMJ_0C3H_VALIDATION_RESULTS.json`: SHA-256 `9a22ebc5b6ccb043f812a911147383cbe6ade89733287f41ebc6c687cb5436a4`
- `CMJ_0C3H_VALIDATION_RESULTS_TABLE.csv`: SHA-256 `0da32cafe2dbccccbade40b95411c13c8b3d3f08a5abf8a16dc72035c7300b74`
- `CMJ_0C3H_ACTION_LOGITS_FREEZE_RECEIPT.json`: SHA-256 `af0f844735b871353ba05d72e28b36578f4dee6731d5af3f61011e7a0d31d2a8`
- `CMJ_0C3H_PARITY_ROOT_CAUSE_VERIFICATION.json`: SHA-256 `7055212affe205f2ca1f837ed9a61b80afeeaf9027b27c79baffd86a452f474f`
- `CMJ_0C3H_PROTOCOL_FROZEN_V2_1.json`: SHA-256 `8e8c2e46022aa8057a759a60d352a56414e4dee089263f9d4b4ba6fa1647ef07`
- `CMJ_0C3H_PROTOCOL_FREEZE_VERIFICATION_V2_1.json`: SHA-256 `e7f2fbebe0d316b419710f62f16b5078e2759cab37038b42e3aa5a30daaee959`
- `CMJ_0C3H_PROTOCOL_AMENDMENT_VERIFICATION.json`: SHA-256 `0af746a35ee4f48bdb85b1dd6c2137cfccef77d189c1132f837c841f178c4264`
- `CMJ_0C3H_WORKLOAD_PROFILE_V2.json`: SHA-256 `a814a8e0964350028c599c31b76960222e392cbb998c27851c6e3d0826fd1b23`
- `CMJ_0C3H_CORE_TESTS_RECEIPT_V2.json`: SHA-256 `c656b7340bf98f5738ce176429646c70c7fb48f92ab37e988c83a9607f4ab7ed`
- `CMJ_0C3H_IMPLEMENTATION_FIX_V2_1.json`: SHA-256 `16da58eb9b3ed0dd62d12c3c6bc39c051213db737407b43d3eff8bb0031c67ba`
- `CMJ_0C3H_ANALYZER_FAILED_RUNS_RECEIPT.json`: SHA-256 `4846818b8bc37c57adb33aa386e18a11473790d1e5f0b899abf17fecce3caa59`

**Stop for researcher review.** Do not initiate CMJ-0C3-E, CMJ-0M, CMJ-1, ridge-grid expansion, refitting, new feature extraction, dev_test/sealed access, online adaptation or SIGReg.

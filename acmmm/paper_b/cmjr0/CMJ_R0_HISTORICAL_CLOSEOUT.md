# CMJ-R0 Historical Closeout — CMJ-0A through CMJ-0C3-H-E

**Stage:** CMJ-R0 — Paper B Research Redirection and Novelty Audit
**Authorization:** research and documentation only; no experiments, training, feature extraction, private data/cache inspection, validation rescoring, dev_test/sealed access, new static interventions, SIGReg, CMJ-R1 execution, CMJ-0M or CMJ-1.
**Verified recovery state:** branch `codex/acmmm-robust-fusion`; expected and local/remote HEAD at recovery start `effc16c644d993a5c2ae4a548991a51a49aeea30`; clean worktree before CMJ-R0 edits.

## 1. Data and evaluation scope (historical provenance)

- **Dataset/task:** authorized HMC v1.1 sleep-staging recordings, 130 authorized subjects, **117,227** 30-second epochs (source_train `80,698`; validation `18,242`; dev_test `18,287`; 21 sealed_final_test subjects disallowed). Raw EDF channel order mapped to canonical cache order **EEG4, EOG2, chin EMG, ECG** (`(N, 8, 3000)` normalized float32 cache; raw recordings 256 Hz per CMJ-0A QA). Five sleep-stage classes: `W, N1, N2, N3, R`. Frozen source-model parameter count is 727,173; seeds `2027/2028/2029`; source/validation/dev_test partition is frozen in `acmmm/paper_b/cmj0a/HMC_FROZEN_PARTITION_MANIFEST.json`.
- **Validation vs dev_test:** CMJ-0B used validation-only tuning and one-shot frozen dev_test scoring (dev_test labels opened only inside frozen `evaluate_dev.py`); CMJ-0C1, CMJ-0C2 and CMJ-0C3-H-E were **validation-only** (`20` validation participants) with no new dev_test access or scoring. Sealed subjects were never accessed.
- **Chronological vs shuffled:** CMJ-0B/0C1 compare `clean_shuffled` (order randomized) with `clean_chronological` (subject epoch order preserved). CMJ-0C2/0C3-H-E use the existing clean + eight corruption streams (`EEG/EOG/EMG/ECG` × `dropout/noise`) with chronology preserved for the corrupted streams and validation-only evaluation.
- **Block-online vs strict-online:** CMJ-0B/0C1/0C2/H-E adaptation is **block-online** (`16` epochs = `8` minutes per update block; all final partial blocks retained), not strict epoch-online causality. No online/adaptive result is claimed beyond the frozen block protocol.
- **Empirical vs causal:** CMJ-0B's large chronology interaction is an empirical property of the frozen block-online protocol and persisted predictions; the hypothesized causal mechanism (chronological small-batch BN statistic shift coupled with entropy minimization) was **not isolated by a new causal ablation** and remains an unverified hypothesis. CMJ-0C1 likewise says its evidence supports the block-statistic shift hypothesis but does not establish the full causal mechanism. All associations remain empirical, not causal claims.

## 2. Stage-by-stage closeout

| Stage | Status / key result | Authoritative evidence |
|---|---|---|
| **CMJ-0A** | Data/environment qualified; 130/130 authorized recordings QA complete; exact channels/order; sealed guard active; no data/model training | `acmmm/paper_b/cmj0a/CMJ_0A_ENVIRONMENT_QUALIFICATION_REPORT.md`, `CMJ_0A_RECORDING_AND_ANNOTATION_QA_REPORT.md` |
| **CMJ-0B** | **`CMJ-0B COMPLETE — PROBLEM QUALIFIED AND IMPLEMENTATION VERIFIED`**; **`PROBLEM QUALIFIED — CONVENTIONAL TTA FAILURE ESTABLISHED`**. Clean shuffled Source-Only F1 `0.746462`; clean chronological BN-Adapt `0.306670` and Tent-PU `0.304298`; chronology interactions `-0.425194` / `-0.429273`; 20/20 subjects negative; independent replay 26/26 VERIFIED | `acmmm/paper_b/cmj0b/CMJ_0B_FINAL_REPORT.md`, `.../CMJ_0B_INDEPENDENT_REPLAY_RECEIPT.json` |
| **CMJ-0C1** | Validation-only normalization-statistics/entropy-update audit; no normalization/adaptation candidate passed all gates. Block-statistic-shift hypothesis supported but causal mechanism not fully isolated; no dev_test access | `acmmm/paper_b/cmj0c1/CMJ_0C1_FINAL_REPORT.md`, `.../CMJ_0C1_VALIDATION_RESULTS.json` |
| **CMJ-0C2** | **`CMJ-0C2 COMPLETE — FEASIBILITY DIAGNOSTICS VERIFIED`**; gates **P PASS, R PASS, D PASS; L FAIL, E FAIL, S FAIL**; cross-modal latent reconstruction qualified; independent residual localization/recovery failed; quality-guided ridge retained as strongest internal baseline; validation-only, no refitting/backbone training | `acmmm/paper_b/cmj0c2/CMJ_0C2_FINAL_REPORT.md`, `.../CMJ_0C2_VALIDATION_RESULTS.json`, independent replay 26/26 |
| **CMJ-0C3-P** | Preparation only; literature/mathematical qualification documented high novelty/preemption risk; CMJ-0C3-E deferred | `acmmm/paper_b/cmj0c3/CMJ_0C3_HISTORICAL_AUDIT.md`, `CMJ_0C3_MATHEMATICAL_ANALYSIS.md`, `CMJ_0C3_LITERATURE_REVIEW.md` |
| **CMJ-0C3-H-P** | Preparation only; readiness/provenance verified; protocol proposal/documentation complete | `acmmm/paper_b/cmj0c3h/CMJ_0C3H_READINESS_REPORT.md`, `CMJ_0C3H_AUDIT_AMENDMENT.md`, `CMJ_0C3H_GAP_REPORT.md` |
| **CMJ-0C3-H-E** | **`CMJ-0C3-H-E COMPLETE — HEADROOM DIAGNOSTICS VERIFIED`**; frozen classification **`ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED`**. H1 FAIL `0.001838` CI `[-0.000447, 0.004290]`; H2 FAIL `-0.017869` CI `[-0.022832, -0.012843]`; H3 diagnostic FAIL `0.002005` CI `[0.001366, 0.002746]`; H4 PASS clean deficits `-0.000185` / `-0.010958`; pointwise CE label oracle (strictly diagnostic, non-deployable) qualifies; replay 22/22 VERIFIED | `acmmm/paper_b/cmj0c3h/CMJ_0C3H_FINAL_REPORT.md`, `CMJ_0C3H_VALIDATION_RESULTS.json` SHA `9a22ebc5...`, `CMJ_0C3H_INDEPENDENT_REPLAY_RECEIPT.json` SHA `7c4fe093...` |

## 3. Retirement of static intervention optimization within the evaluated action space

The CMJ-0C3-H-E frozen action space (21 primary actions: Source-Only, per-modality mask/full_replace/interior partial α∈{0.25,0.50,0.75}; 4 external mean references; fixed frozen CMJ-0C2 ridge predictors/gates/classifier; no refitting) is **retired as a static intervention optimization direction**. The defensible conclusion is:

- No deployable intervention-selection policy passed the frozen headroom gates H1/H2/H3; only the strictly non-deployable pointwise label-informed CE oracle qualified.
- H1 CFFA did not meaningfully beat quality-guided ridge; H2 interior partial replacement did not beat the best endpoint; H3 stream-global Macro-F1 label oracle added negligible gain over CFFA; H4 clean preservation passed.
- Label oracles are diagnostic only and not deployable adaptation evidence; pointwise oracle gains alone cannot qualify practical method development.
- **Preserve** the exact classification string `ORACLE_ONLY_HEADROOM — PRACTICAL OPPORTUNITY_NOT_QUALIFIED` and all frozen CMJ-0C3-H-E artifacts unchanged; do not reinterpret this negative practical-headroom result as evidence of methodological novelty or publishability.

## 4. Pointwise oracle discrepancy reconciliation (CMJ-R0 erratum)

**Authoritative frozen values** (verified from `CMJ_0C3H_VALIDATION_RESULTS.json` and independent replay receipt check `R17`):

- Pointwise CE oracle aggregate gain vs quality-guided ridge: **`0.16797259`** (full precision independent replay `0.16797258975461885`), 95% CI **`[0.15387424, 0.18320781]`** (replay `[0.15387423855554588, 0.18320780606941603]`); `pointwise_qualifies = True`.
- Per-condition pointwise gains (quality reference): EEG_dropout `0.18612373`, EOG_dropout `0.15065946`, EMG_dropout `0.14435783`, ECG_dropout `0.14654390`, EEG_noise `0.21103049`, EOG_noise `0.17704593`, EMG_noise `0.17550242`, ECG_noise `0.15251695`.

**Reconciliation:** `CMJ_0C3H_FINAL_REPORT.md` already records the rounded authoritative value `0.167973 [0.153874, 0.183208]`. The prior CMJ-0C3-H-E closeout summaries in `MEMORY.md`, `AGENTS.md`, `HANDOFF.md`, `PROGRESS_TRACKER.md` and `DECISION_LOG.md` (PB-D-047) mis-transcribed the same statistic as `0.168009` / `[0.153859, 0.183193]` (a transcription error, not a change in computation, protocol, selection or classification). CMJ-R0 corrects the active governance summaries to `0.16797259` / `[0.15387424, 0.18320781]` and records the correction in `DECISION_LOG.md` PB-D-048; **frozen numerical artifacts, validation results JSON, independent replay receipt, protocol files and final report are preserved unchanged**. The classification and H1–H4 gate outcomes are unaffected.

## 5. Frozen-artifact preservation and stop state

- CMJ-0C3-H-E protocol lineage, validation results, replay receipt, resource receipt, failure receipts and historical CMJ-0A/0B/0C1/0C2/0C3 artifacts remain unchanged by CMJ-R0. No private data/labels/logits/checkpoints were inspected or committed.
- **Stop after CMJ-R0.** No CMJ-R1 execution, CMJ-0C3-E, CMJ-0M, CMJ-1, new static intervention, SIGReg, dev_test/sealed access or validation rescoring is authorized by this audit.

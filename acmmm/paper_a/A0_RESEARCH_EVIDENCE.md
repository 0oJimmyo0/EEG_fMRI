# A0 — Consolidated Research Evidence for Paper A

**Date:** 2026-12-19  
**Branch / Worktree:** `codex/acmmm-audit` / `.work/acmmm-audit`  
**Verified Base Commit:** `bcc0ae0ac1db98952f973b640fbc15230576ea3e`  
**Stage:** A0 diagnostic research preparation only. No literature review, new data acquisition, checkpoint download, training, assessment rescoring, or sealed-partition access was performed. Historical TIL decisions are preserved; **TIL-2 remains blocked**.

## 1. Purpose and Evidence Standard

Paper A asks when multimodal benchmarks exhibit **useful non-additive predictive interaction**, separating interaction from additive utility, calibration/logit scale, estimation error, and measurement limitations. This consolidation records only findings already verified in committed ACM MM reports and public-safe aggregate artifacts at the base commit. Numbers are descriptive development evidence unless a stage explicitly says otherwise.

The central decomposition used across TIL work is:

- `U = R(selected_uni) - R(selected_add)`
- `I = R(selected_add) - R(int_erm)`
- `M = R(selected_uni) - R(int_erm) = U + I`

where lower `R` is better and the primary metric is stable unclipped group-macro NLL when specified. Positive `U` means multimodal additive fusion beats the selected unimodal predictor; positive `I` means an interaction-capable predictor improves over the selected additive comparator; positive `M` is total multimodal gain over the selected unimodal predictor. Comparator identity, calibration, model capacity, metric clipping, and sample/group structure materially affect all three quantities.

## 2. Verified Evidence by Program

### 2.1 NeuroPlatonic stages (ACM MM MM-3A through MM-5D)

| Stage | Scope / status | Verified result | Interpretation limit |
|---|---|---|---|
| **MM-3A** | NATVIEW development, 2 eligible roles (`K=13/8`), `C0/C5` timing sensitivity; **PARTIAL / inconclusive** | 84-entry geometry matrix; only `2/84` observed CKA values exceeded every cyclic shift. D1 shifted geometry was concentrated in one role; conventional features/random controls comparable or larger in several cells. D2 centered-vs-two-context effects changed sign or vanished. D3 ridge/RRR-4/CCA retrieval was mostly near/below the fixed macro reference (`0.292`). No confirmation; no NeuroPlatonic training. | Small galleries, ambiguous timing, shared run/stimulus dependence; C0/C5 are sensitivity conventions, not verified synchronization. |
| **MM-4A** | `ds002725` 3 development subjects, `K=44`, 40-s windows; **executed, training NOT triggered** | Technical synchronization/spatial gates passed; 450-ROI support complete. Unresidualized `EEG_bp_cov -> ROI-450` LOSO MRR near chance (`0.0994` chance; Ridge `0.1090/0.1042` at `lag0/lag4s`) and CKA `0.4432/0.4463`. Nuisance controls were strong (`Motion -> ROI-450` CKA `0.4876/0.4941`; `TrialTiming` MRR `0.1263/0.1252`; `FEELTRACE` MRR `0.1187/0.1160`). `AllNuisance`-residualized `EEG_bp_cov` collapsed to chance (`0.0978–0.1003`). Foundation encoders did not improve over conventional/random references; removing `proj_out` did not rescue retrieval. | Nuisance-dominated passive listening; small cross-subject training set; residualization controls only modeled nuisance terms. |
| **MM-4B** | `ds002725` within-subject vs LOSO, temporal readouts, low-sample PCA; **executed** | `N2_stim_behav`/`N3_all` `y_only` residualization drove LOSO retrieval to chance (`0.0914–0.1003`). `xy_both` symmetric residualization was shown to inject evaluation-time shared nuisance structure into pure noise (MRR `0.6558`/`0.9558`) and was rejected; `y_only` stayed near chance. `within_22` beat matched LOSO under `N0` (`0.2060` vs `0.1612`) but fell below chance after `N3_all` (`0.1363` vs chance `0.1678`). Ordered temporal readouts did not consistently beat global mean; PCA did not rescue `N3`. | Doesn't prove no shared neural information exists; shows weak/confounded passive-listening observability and a critical residualization pitfall. |
| **MM-4C** | Functional observability & artifact-controlled alignment; **Decision T** | `ds002725` lacks stimulus IDs/audio; joystick `Motor_cursor` predicts valence/arousal at LOSO `r=0.9435/0.9503`; within-run affect observability weak; `ROI-450` LOSO `r=0.61–0.67` had weak within-run `r=0.11–0.15`; `N1` incremental EEG result was inconsistent across folds/MSE (`uniform_a100` failed; block-aware `delta_r` shrank to `+0.0176`). | Passive music is not a clean functional-alignment benchmark; active-task ATR was deferred/access-blocked, not scientifically rejected. |
| **MM-5C / MM-5B-O** | `ds006040` `N=8`, 32 runs, 269 windows, native token caches, active-task C1–C4; **NO-GO** | `ROI_raw` `P1` bAcc `0.7743` was a run-level artifact; corrected `ROI_clean` was chance (`P1=0.5065`, `P2=0.5029`). Cross-modal retrieval near chance (`pooled_36` chance `0.1241`), continuous ROI `delta_r=-0.0512` (raw), calibration budgets `B=1..7` flat, native temporal readouts not superior. | Pooled cross-task formulation did not establish correspondence; corrected ROI showed the apparent signal was shortcut/artifact. |
| **MM-5C-Q / MM-5C-R / MM-5D** | Task-conditioned `GRAD`-only re-evaluation and prospective test; **NEGATIVE / KEEP NO-GO** | Development `GRAD`-only `CB_pre_enc -> ROI_clean` reached `0.2934` (`p=0.01`) in MM-5C-Q, but controlled re-evaluation (`R0–R6`) failed all reopening criteria (`R6` `pooled_36` MRR `0.1146–0.1236` below permutation null mean `0.1265`/p95 `0.1397`; `C2 delta_r=-0.0026`). Prospective `sub-010..017` failed all 4 gates: `CB_pre_enc=0.2052` vs chance `0.2092`, random mean `0.2111` (diff `-0.0059±0.0119` SE), `Timing_2D=0.2235`, `EEG_bp_cov=0.2074`, matched-gallery `GRAD–IMGRAD` interaction `+0.0065±0.0245` SE. | Demonstrates why development-only advantages require prospective held-out qualification and matched random/control comparisons. |

### 2.2 NeuroComplement (NC-0 / NC-0R)

- **NC-0** was superseded after a fidelity audit; its historical negative result is preserved.
- **NC-0R** (`ds006040` `GRADON`, `N=7` primary LOSO, 111 windows; 12-model comparison; Task D not executed): modest unimodal EEG signal (`N1_eeg` R² `+0.0270`; `F1_nuis_eeg` `+0.0889`), no fMRI generalization (`N2_fmri` `-0.0263`; `F2_nuis_fmri` `-0.1216`), fusion did not beat EEG-only (`N3_fusion`: `r2_gain=-0.01716`, `3/7` wins; `F3_nuis_fusion`: `r2_gain=-0.03204`, `4/7` wins). Sensitivities and within-subject splits did not rescue complementarity. Primal replay matched `2.005e-15`.
- **Finding:** under the audited behavioral target and offline ROI preprocessing, there is insufficient evidence of EEG+fMRI behavioral complementarity. This is not a universal impossibility proof for `N=7`.

### 2.3 Granularity-aware cross-modal transfer (GT-0/1/2/2-V)

- **GT-0 synthetic:** with all 160 student training samples already cleanly labeled, no KD method exceeded `unimodal` (`0.5615`) or `label_smoothing` (`0.5590`); exact-pair KD collapsed under 100% pairing corruption (`0.5180`), while event-level KD stayed at `0.5600`.
- **GT-1 synthetic label-scarce (`32` labeled / `128` unlabeled, 10 seeds):** all 4 feasibility gates passed on primary `50%` cross-event mismatch; `event_level_soft` `0.5710` beat strongest student baseline (`+0.1083±0.0150` SE, `10/10` wins), exact-pair soft (`+0.1063`), and shuffled-event teacher (`+0.1390`); hard/soft event-level nearly identical (`0.5707` vs `0.5710`).
- **GT-2 real CMU-MOSI (`valid`, 5 seeds; `test` sealed):** **NEGATIVE**. Teacher controls passed (`text` LR `0.7016`; MLP `0.6908`; student audio LR `0.5833`), but on `scarce_20` `50%` cross-segment mismatch the text teacher was much weaker than synthetic (`0.6908` vs `0.9838`); student-only baselines (`supervised_event_agg=0.5499`, `student_event_pseudo=0.5397`) outperformed all teacher transfer methods (`event_level_soft=0.5301`, `exact_pair_soft=0.5353`); Gates 1–2 failed.
- **GT-2-V audit:** confirmed/fixed two implementation defects (hard auxiliary-loss mask mismatch and empty-mask fallback), restored frozen `weight_decay=1e-4`, and replayed all four historical gates (`max_diff < 1e-12`). Development-only observability showed weak word-level teacher reliability (`inst_bacc=0.5381` unlabeled; cross-modal segment agreement `0.4029`); after repair `strongest_student=0.5168` still beat `event_level_soft=0.5053` (`-0.0115±0.0246` SE, `3/5` wins). Recommendation: `CLOSE CURRENT FORMULATION`.
- **Finding:** hierarchical event-level supervision can work in a controlled synthetic label-scarce regime with a strong teacher, but the formulated real-data transfer did not outperform student-only baselines on CMU-MOSI; label/teacher SNR and cross-modal observability limit transfer.

### 2.4 TIL-HUST and TIL-MMSA

- **TIL-1 initial (`PARTIAL SUPPORT — RESEARCHER REVIEW REQUIRED`):** qualified HUST Motor and MMSA; HAC blocked by missing isolated dependencies at that stage. HUST showed apparent source gain `G_source` vs `add_cap` on 10/20/30 Hz (`+0.0809/+0.0680/+0.0201`) and EMAP non-additivity (`+0.0537..+0.2568`), but MMSA source gain was `+0.0075±0.0120`; 3-family and dataset-family progression criteria were unmet.
- **TIL-1-V audit:** exact seeded refit reproduced historical logits (`0.0`); independent replay `18,400` checks `max_abs_diff=1.42e-14`.
  - **HUST:** apparent gain is **comparator-sensitive**. Against the source-selected additive comparator, `G_add_sel` was `-0.0163/-0.0059/-0.0185/-0.0690` across `5/10/20/30HZ` (`0/4` positive; `add_indep` selected in 18/20 fits, `add_joint` in 2/20). Fusion beats selected unimodal (`+0.0342..+0.0906`), and EMAP non-additivity was robust, but interaction did not beat the strong additive comparator. Source roles share the same 18 physical recordings across chronological blocks. Temperature scaling was unstable on near-ceiling source-select splits.
  - **MMSA:** **FEATURE PROVENANCE UNRESOLVED**: English MOSI vs Mandarin SIMS; post-standardization `38.64%` of SIMS `audio_25d` entries exceed `|z|>10`; clipped vs unclipped target contrasts differ strongly (`1.90` vs `14.12`). No verified cross-lingual/cross-scale interaction claim is supported.
- **Finding:** HUST demonstrates additive multimodal fusion and non-additive readout behavior; it does **not** establish interaction gain over the strongest source-selected additive comparator. MMSA is feature-provenance limited. Neither result licenses the claim that the datasets contain no interaction information.

### 2.5 TIL-HAC (TIL-1H)

- **Final HAC decision:** **`HAC INTERACTION NOT ESTABLISHED`**. Historical H2/H5 verified; HAC development qualification; 3 LODO configs; 5 seeds; unclipped group-macro NLL.
- **Source assessment (`AC / HC / HA`):** `U_src = +0.068868 / +0.060444 / +0.018141`; `I_src = -0.005877 / -0.007659 / +0.014599`; `M_src = +0.062991 / +0.052785 / +0.032740`; positive seeds `1/5,2/5,4/5`; positive source groups `32.98%,30.16%,23.04%`; source EMAP gaps `+0.006165/+0.018953/+0.016120`; temperature-scaled `I_src = -0.019242/-0.022873/+0.004012`. All configs fail frozen source-interaction gates; Gate 4 physical group independence remains unresolved.
- **Target descriptive (`AC / HC / HA`):** `I_tgt = +0.028883 / +0.019105 / +0.044768`; no configuration is source-qualified, so `L_I` is descriptive only.
- **Official ERM baseline (single-seed, 20 epochs, 3 configs):** official-protocol combined target top-1 accuracy mean `65.608%` (`70.2235/77.1523/49.4485%`); TIL-compatible final-epoch target-test-only mean `62.962%`; published Table 1 V+A reference mean `68.93%` is context, not a reproduction target. `AudioAttGenModule` was newly initialized; offline frozen-feature TIL models are distinct from the official ERM recipe.
- **Limitations:** only `297/3357` videos are exactly 24 fps; official timing vs corrected timing differs in `3,053` clips; approximate physical group independence/duplicate clusters/mixed-label animal groups; HAC is one development benchmark family, not independent family replication.

### 2.6 TIL-1P (HAC representation interface and readout diagnostic)

**Final decision:** **`MIXED OR INCONCLUSIVE EVIDENCE`**.

- **P0:** confirmed historical residual predictor extended `add_cap` rather than the source-selected additive comparator (mean source residual gain vs selected additive `-0.010178/-0.007327/+0.001949`), and historical fitter trained unapproved MRO (`338,633` params). Both fixed only in versioned `models_v3p.py`; historical artifacts preserved.
- **P1 synthetic:** 10 regimes × 5 seeds passed G1–G10 after preserving and fixing a first-run oracle population-law bug. Learnable interaction existed when information was preserved (`full_information` learned `I=+0.1407/+0.1246` source/target; interaction-preserving compression `+0.1728/+0.1489`), disappeared under unimodal-sufficient interaction-destroying compression (`-0.0014/+0.0029`) and temporal averaging (`-0.0016/+0.0030`) with `U` preserved, tracked analytic oracle under random compression (`learned +0.0288/+0.0197` vs oracle `+0.0268/+0.0184`), and underfit control exposed optimization/readout failure (`learned -0.0032` vs oracle `+0.1700`).
- **P2 HAC interfaces:** `R00/R10/R01/R11` = official-24fps vs corrected decoded PTS + global vs native flattened temporal features; clean extraction `3357/3357` clips, R00 historical parity exact `0.0`. Corrected timing differs official in `3,053` clips; native temporal grids are not one-to-one across modalities; no interpolation/alignment.
- **P3 HAC factorial assessment:** both frozen screens failed (`representation_screen=false`: all three contrasts passed `0/3` configs; `readout_screen=false`: both alternatives `0/3`). Source `timing_global` ΔI was positive in all configs (`+0.0076/+0.0122/+0.0092`, positive seeds `4/5,5/5,4/5`) but below the predeclared `>=0.02` gain/new-I threshold and failed ΔM/ΔU criterion; native temporal pooling ΔI was negative (`-0.0219/-0.0147/-0.0265`) source. Target descriptive signals were partial (`pooling_official` AC `+0.0438`, HA `+0.0978`; combined HA `+0.0757`; lowrank HA `+0.0573`). Frozen partial-signal precedence yielded `MIXED OR INCONCLUSIVE EVIDENCE`.
- **P4 verification:** replay `96,767` checks (`96,239` core max `0.0`; `528` seed-0 provenance max `7.629e-06` over 12 state files/480 forward predictions), `61` gate checks; P4 tests `23/23`; suites `99/99` and `164/164` at the time of execution.
- **Limitations/audit points:** P3 post-run singleton-`sd` aggregation fix preserved pre-fix JSON and changed no metrics/decision; representative provenance covers seed 0 only; EMAP projection operator was not re-run independently from saved weights in P4 (metrics/gap replayed from stored projected/original logits); residual total params not capacity-matched; physical group independence unresolved. Details in `A0_IMPLEMENTATION_AUDIT.md`.

## 3. Supported Findings vs Hypotheses

### 3.1 Findings supported by verified evidence

1. **Comparator choice can manufacture apparent interaction gains.** HUST's `G_source` versus capacity-bottlenecked `add_cap` reversed to null/negative against source-selected `add_indep/add_joint`; TIL-1P confirmed a historical residual extension defect. Strong source-selected additive comparators are required.
2. **Calibration and clipping can materially change interaction conclusions.** HUST temperature scaling became boundary-unstable on near-ceiling source-select; MMSA clipped vs unclipped target NLL differed substantially (`1.90` vs `14.12`); TIL-1P temperature scaling did not create positive screens.
3. **Feature provenance and preprocessing can dominate apparent interaction.** MMSA language/audio-scale mismatch (`38.64%` `|z|>10`) and HAC 24-fps/native temporal correspondence mismatch are concrete examples; feature identity must be audited before interpreting interaction.
4. **Shortcut/nuisance structure can mimic cross-modal correspondence.** `ds002725` passive-listening retrieval collapsed under stimulus/affect/motion nuisance residualization; `xy_both` residualization produced fake high retrieval; `ds006040` `ROI_clean` showed apparent task signal was artifact, and prospective `GRAD` correspondence failed.
5. **Synthetic qualification can separate representation loss, optimization/readout underfit, and calibration.** TIL-1P P1 demonstrated clean known-answer separation using analytic oracles, with fail-closed replay/tests.
6. **Real-data positive interaction evidence remains unestablished in the audited ACM MM programs.** HUST has additive fusion but no strong-additive interaction gain; HAC/TIL-1P is NOT ESTABLISHED / MIXED; MMSA is provenance-limited; NeuroPlatonic/NeuroComplement/GT-2 are negative or closed. This does **not** prove absence of interaction information in HAC, HUST, or other datasets.
7. **A0 audit confirms TIL-1P core numerical/screening implementation matched its frozen protocol after the documented singleton-`sd` fix, with residual verification/design limitations listed above.**

### 3.2 Hypotheses and questions not established

- Whether HAC or HUST contain interaction information inaccessible to the tested interfaces/readouts/sample sizes.
- Whether corrected physical timing or native temporal representations improve interaction utility on HAC (current screen failed, with partial positive source timing signals only).
- Whether a different readout/architecture or sample size can recover interaction on HAC/HUST or future candidate benchmarks.
- Whether Hateful Memes, FakeAVCeleb, or MUStARD are suitable interaction benchmarks or positive controls; they are **candidates only**, not approved acquisitions and not established positive controls.
- Any population-level or causal claim about multimodal interaction, and any NeuroPlatonic training claim (NO-GO; TIL-2 remains blocked).

## 4. Cross-Program Methodological Lessons for Paper A

- **Separate U, I, M and pair-level/group-level effects.** Report selected comparators, identities, and per-group/per-seed variability; do not collapse into one accuracy/NLL contrast.
- **Audit labels, roles, group splits, and donor interventions.** Source_train/source_select/assessment isolation, role-closed donors, invariant unimodal models under modality-B repairing, and no sealed/locked leakage are mandatory.
- **Treat calibration as a sensitivity axis, not a nuisance.** Report unclipped primary NLL, clipped sensitivity, bAcc/F1 (calibration invariant), source-only temperature calibration with bounds/flags, and both raw/temperature-scaled decompositions.
- **Match capacity and record complexity.** Parameter counts, hidden widths, ranks, trainable/frozen components, feature dimensions, temporal support, and optimization budget must be reported; residual/frozen-base models need special accounting.
- **Test measurement limits and dependence interventions explicitly.** EMAP, class/group-conditioned re-pairing, temporal/support controls, nuisance residualization, synthetic oracles, and permutation/negative controls expose artifacts before interpretation.
- **Qualify datasets before scoring.** Source-backed preprocessing/versioning, licensing/access, modality pairing, group independence, class/sample counts, positive/negative controls, and pre-score protocol freeze are prerequisites.

## 5. Evidence Pointers

- NeuroPlatonic/NeuroComplement/GT/NC reports: `acmmm/audits/MM_3A_SCIENTIFIC_DIAGNOSTIC_REPORT.md`, `MM_4A_EXECUTION_REPORT.md`, `MM_4B_EXECUTION_REPORT.md`, `MM_4C_EXECUTION_REPORT.md`, `MM_5C_EXECUTION_REPORT.md`, `MM_5CQ_EXECUTION_REPORT.md`, `MM_5CR_EXECUTION_REPORT.md`, `MM_5D_EXECUTION_REPORT.md`, `NC_0_EXECUTION_REPORT.md`, `NC_0R_EXECUTION_REPORT.md`, `GT0_EXECUTION_REPORT.md`, `GT1_EXECUTION_REPORT.md`, `GT2_EXECUTION_REPORT.md`, `GT2V_EXECUTION_REPORT.md`.
- TIL reports: `acmmm/til/TIL_1_FINAL_REPORT.md`, `TIL_1V_EXECUTION_REPORT.md`, `TIL_1R_FINAL_REPORT.md`, `TIL_1H_FINAL_REPORT.md`, `TIL_1P_FINAL_REPORT.md`, `TIL_1P_INTERACTION_RESULTS.md`, `TIL_1P_SYNTHETIC_QUALIFICATION_REPORT.md`, `TIL_1P_FEATURE_FIDELITY_REPORT.md`, `TIL_1P_INDEPENDENT_VERIFICATION_REPORT.md`.
- Paper A A0 companion documents: `A0_IMPLEMENTATION_AUDIT.md`, `A0_DIAGNOSTIC_INTERFACE.md`, `A0_BENCHMARK_QUALIFICATION_CHECKLIST.md`, `A0_FINAL_HANDOFF.md`.

# D0 — Research gap matrix and candidate direction assessment

**Purpose:** map the unresolved scientific gaps left by D0, evaluate four candidate directions against verified historical evidence and the verified literature, and rank them. This document does not authorize experiments; it informs the proposed research plan (`DIAGNOSIS_PROPOSED_RESEARCH_PLAN.md`).

**Evidence labels:** `[H]` verified/exploratory historical project evidence; `[L]` peer-reviewed literature with official public code; `[D]` D0 exploratory retrospective diagnostic; `[O]` proposed/untested.

---

## 1. Gap map: what D0 established and what remains open

| Gap | Current evidence | Failure explanations still compatible | Why it matters | Minimal evidence needed |
|---|---|---|---|---|
| G1. Is the fixed 12-participant joint-64 EEG→BOLD task learnable to materially higher skill by a properly implemented supervised model? | No full-12 joint-64 supervised run exists; only 4-person bridges (NeuroBOLT 30ep .277/.241, UnEBOLT 20ep .235/.271, CBraMod 50ep .269/.265) and 4-epoch smokes; P0/T1 frozen readouts have held-out R² .04–.09 [H] | D, E, C, G, A | If supervised full-12 joint64 also plateaus near R²≈.05, frozen-readout failure is less about missing adaptation; if it reaches substantially higher skill, our prior conclusions are setup-limited | Full-12 joint64 supervised UnEBOLT/CBraMod reference with fidelity gates and learning curves [O] |
| G2. Does pooled frozen linear readout discard accessible pretrained information? | All project results use pooled 800-d frozen features + linear/banded ridge; Round 2 ordered>shuffled; Stage D depth exploratory; literature shows frozen linear probing weak and pooling/head artifacts; no verified peer-reviewed+code EEG→BOLD native-token vs pooled study [H][L][D] | C, E, F, A | Distinguishes "representation lacks info" from "readout cannot access it" — central to whether the scientific hypothesis is wrong | D1 matched readout ladder: pooled linear → pooled nonlinear → native tokens → limited adaptation/LP-FT → full FT → scratch, same folds/tuning budget [O] |
| G3. Is the weak incremental effect due to regularization/readout optimization or genuine redundancy? | T1 alpha interior but heavy shrinkage; banded gamma flat/unstable; F3≡F1 exactly; F7/F8 fusion worse than F1; pretrained features ~18% linearly predictable from conventional out-of-fold; effective ranks 7–42; no fair per-family tuning of adaptation [H][D][L] | E, C, A, F | Determines whether fusion/readout failure is fixable methodologically or evidence of no incremental information | D2 prespecified regularization diagnosis + stable per-block/target-specific penalties or dimensionality reduction, fair tuning, selection stability [O] |
| G4. Does preprocessing/scale/domain mismatch explain the failure pattern? | 5-dev preprocessing factorial showed large absolute changes and LaBraM advantage reversal; random encoders improved as much; pretrained CBraMod raw feature variance tiny (~0.18 vs 310 band power); no full-12 harmonization/scale audit; official-vs-project filter/env differences [H][D][L] | F, E, H | Could be a fixable confound; ignoring it risks false conclusion | Full-12 training-only preprocessing/scale comparison (release-direct, centering, 0.5 Hz, 1–45 Hz) with matched folds/readouts and scale-aware standardization check [O] |
| G5. Is paired-data scarcity the bottleneck? | 12 training participants/15 scans; overlapping windows ~86.9%; only scalar 4→12 diagnostic (.277→.334, confounded/single-seed); no matched 3/6/9/12 curve; literature: scan duration and window diversity can matter as much as subject count, per-participant overhead makes longer scans cost-effective [H][L] | B, E, G, D | Decides whether collecting/allocating more paired data is justified and how (more participants vs longer scans) | D3 matched participant-budget learning curves (3/6/9 and full 12, identical draws, fixed outer test) for strongest baselines/readout; report N, scans, minutes separately [O] |
| G6. How much of held-out BOLD variation is recoverable at all (observability ceiling)? | Low held-out R², static FC >> dynamic FC, residual dominated by slow fluctuations; timing shifts collapse r to ~0; no noise-ceiling/confound analysis; literature: noise-ceiling estimators can underestimate true ceilings in heterogeneous inter-subject regimes; nuisance signals can reach high apparent cross-modal performance [H][D][L] | G, C, B, F | Needed to avoid over-interpreting low R² and to calibrate claims; also needed for any ICML-level principle | D0/D1-compatible reliability/noise-ceiling analysis with explicitly justified estimator(s) and confound/nuisance controls; do not misuse repeated-stimulus methods on unrelated resting segments [O] |
| G7. Can subject-specific calibration improve cross-modal transfer? | No subject calibration runs in project; literature: Rest-Tuning 1–3 min rest calibration, SATTC label-free test-time calibration, Duala ~1 h new-subject LoRA/alignment, Long-scans ~30 min optimum; generic calibration novelty preempted but cross-modal BOLD calibration curves absent [H][L] | F, B, C, E | Potential practical improvement and distinguishability from population-level failures; must differentiate from Rest-Tuning/SATTC | Calibration-budget curve (0 / 1–3 / 10 / 20–30 min) for held-out participants with matched readout and calibration-only selection [O] |
| G8. Does training-time fMRI supervision improve downstream EEG-only representations? | Direct S3 never run; S1 BOLD-proxy failed 0.75%; S2D-FMRI downstream feasibility had unresolved ISRUC provenance/convergence and ERP gate failure; literature crowded (CMD-AD partial code, Band2Net/FRIST no code) but no fully reproducible simultaneous-BOLD privileged regression study [H][L] | B, D, E, F, novelty risk | Original ICML hypothesis untested; high novelty/feasibility risk | Only after reliable downstream EEG task pipeline + BOLD prediction signal; decisive A1–A5 matched exposure/shift controls [O] |
| G9. Is there a generalizable principle/regime map beyond one cohort? | Single NeuroBOLT cohort, 12 training participants, one atlas, one random CBraMod seed; independent NATVIEW work exists only for ACM MM acquisition/preprocessing; literature has larger EEG→fMRI datasets/methods emerging [H][L][D] | B, A, G, novelty | Determines ICME vs ICML scope and generality of claims | Independent cohort (NATVIEW or other verified simultaneous dataset) separated into independent evaluation vs additional-cohort training; multi-operator/multi-atlas sensitivity [O] |

---

## 2. Candidate direction assessments

### Direction A — Data- and adaptation-dependent cross-modal transfer (refined)

**Precise research question.** Under what paired-supervision and adaptation conditions (frozen pooled vs native-token/nonlinear readout vs limited/LP-FT vs full adaptation vs architecture-matched scratch; 3/6/9/12 participants and scan-duration budgets) does EEG foundation-model pretraining provide cross-modal BOLD-prediction generalization benefit beyond conventional physiological features and scratch training, after candidate training-fidelity and noise-ceiling controls?

**Closest published prior work.** NeuroBOLT (NeurIPS 2024), UnEBOLT (MIDL 2026), MARBLE (MICCAI 2026) for EEG→BOLD supervised models; ST-EEGFormer (ICLR 2026), EEG-FM-Compass (NSR 2026), EEG-FM-Bench (ICML 2026), BrainPEC (NeurIPS 2026), Brain-OF (NeurIPS 2026) for frozen vs adapted EEG-FM evaluation/probing; LP-FT (ICLR 2022) for distortion/adaptation; Dani & Liebe (MICCAI 2026)/Rest-Tuning (NeurIPS 2026) for efficient adaptation/calibration; Ooi et al. (Nature 2025) and scaling-laws (NeurIPS 2023) for N vs duration; banded ridge (NeuroImage 2022) for feature-space variance decomposition; noise-ceiling estimators (NeurIPS 2026).

**Established vs unresolved.** Established [L]: frozen linear EEG-FM probing is generally weak; fine-tuning/adaptation often helps; generic subject calibration and EEG→BOLD architectures exist; noise-ceiling and nuisance controls are mandatory. Unresolved [gap G1–G6]: whether EEG FM pretraining adds **BOLD-predictive** value beyond conventional features and matched scratch training on a matched protocol; how that value depends on adaptation scope and paired-data budget; how much held-out BOLD variance is accessible at all; how preprocessing/regularization interact with it. No verified peer-reviewed+code study closes this exact question [L].

**Distinct contribution.** A rigor-first diagnostic/empirical framework for cross-modal transfer that (a) supplies the missing matched full-12 joint-64 supervised reference and readout-accessibility ladder, (b) maps pretraining benefit as a function of adaptation scope and paired-data budget with fair per-family tuning and random-init/band-power controls, (c) reports noise-ceiling/confound-normalized effect sizes and feature-space shared/private variance rather than raw correlations, and (d) tests generalization to an independent cohort/condition where feasible. For ICME: rigorous multimodal empirical study. For ICML: only if it yields a reproducible quantitative regime principle (e.g., scaling/benefit transition predicted from representation accessibility × paired data × target reliability) validated out-of-cohort and against theory — not merely "we benchmarked X vs Y on EEG→fMRI."

**Smallest decisive experiment.** D1: on the existing 12 training participants, four outer participant-grouped folds, run a matched readout/adaptation ladder on the same splits: (1) band power Ridge, (2) frozen pooled CBraMod Ridge, (3) frozen pooled CBraMod compact nonlinear readout (capacity-matched), (4) frozen native-token CBraMod + structured readout, (5) limited/LoRA adaptation, (6) LP-FT, (7) full fine-tuning, (8) architecture-matched scratch training. First pass fidelity gates (synthetic known-mapping recovery, subset overfit, finite gradients, parameter updates/trainable masks/optimizer groups, checkpoint reload parity, metric replay, leakage checks). Primary contrast: does any pretrained arm beat band power and matched scratch under prespecified practical threshold and fair tuning?

**Required data.** Existing training-role NeuroBOLT release/caches; no development/locked test access without separate approval; potential independent-cohort data only via separate governance decision.

**Necessary controls.** Architecture-matched random-init/scratch; band power + covariance controls; same participant folds/scans/support; fair per-family LR/regularization/epoch budget; calibration-only checkpoint selection; random-feature/BrainPEC-style or erasure controls where relevant; timing/scan-start/nuisance controls; feature-scale/harmonization controls; independent metric replay; no held-out test selection.

**Implementation risk.** Medium–high: new supervised full-12 pipeline (UnEBOLT/CBraMod) historically untested; environment mismatches block README-exact NeuroBOLT; native-token/adaptation code must be source-grounded and audited; risk of protocol mistakes is exactly what D1 gates address. Low risk for frozen readout arms (mostly existing code/caches).

**Compute requirements.** CPU for frozen readouts/regularization diagnostics (tens of CPU-hours at most); GPU for supervised/adaptation arms (historical 4-person full bridges: NeuroBOLT 1.12 GPU-h, UnEBOLT 0.91 GPU-h, CBraMod 0.88 GPU-h including preflights/folds; full-12 joint64 will be more but likely bounded to tens of A6000 GPU-hours depending on grid; profile first before scaling). No new data downloads required for primary D1.

**Potential overlap with ACM MM.** Low if focused on forward EEG→BOLD prediction/training fidelity/adaptation-conditioned transfer; **high** if reframed around shared latent geometry, alignment, retrieval or representation similarity. Must avoid ACM MM's independently pretrained EEG/fMRI geometry/alignment/retrieval/view-selection contributions; sharing raw data/features alone is not overlap.

**ICME suitability.** High: focused multimodal signal-processing/empirical study, rigorous controls, clear practical relevance, single-cohort + optional independent cohort; can be presented as a decisive diagnostic of when EEG FM pretraining helps cross-modal BOLD prediction.

**ICML-level contribution requirements.** Must go beyond benchmark comparison: a generalizable quantitative principle/regime map linking adaptation scope, paired-supervision budget (participants vs minutes), target reliability/noise ceiling, and pretraining benefit; validated on an independent cohort and across at least two operators/processing conditions or tasks; with a falsifiable theory or decomposition and strong controls (random-init/scratch, band power, nuisance, noise ceiling). Without that, target ICME only.

**Prespecified stopping criteria.** Stop/reposition to a narrow empirical ICME report if: (i) fidelity gates fail and cannot be repaired within two bounded attempts; (ii) full-12 joint64 supervised reference also achieves held-out R² near the frozen baseline (~≤.10) with flat learning curves and no arm beats band power by ≥2% relative NMSE / ≥9 of 12 participants (or equivalent prespecified practical threshold); (iii) native-token/adaptation ladder shows no gain over pooled linear at matched capacity; (iv) independent confirmation fails or D1 yields implementation/provenance ambiguity. Do not chase another architecture.

---

### Direction B — Subject-specific cross-modal calibration

**Precise research question.** Does limited EEG-only subject calibration (e.g., 1–3 min resting, ~10–30 min paired/EEG-only) improve transfer of a population-level EEG→BOLD predictor to unseen participants, and how does calibration benefit trade off against additional participants/scan duration?

**Closest published prior work.** Rest-Tuning (NeurIPS 2026) calibrates frozen EEG FMs with 1–3 min unlabeled rest across tasks/sessions; SATTC (CVPR 2026) label-free test-time calibration of frozen EEG embeddings; Duala (CVPR 2026) ~1 h new-subject LoRA/alignment avoids 41% retrieval collapse; Ooi et al. (Nature 2025) N vs scan-duration economics; ICLR 2026/NSR 2026 few-shot within-subject vs LOSO.

**Established vs unresolved.** Established: subject-specific calibration is effective and cost-efficient in EEG decoding / fMRI visual decoding; naive subject fine-tuning can distort representations. Unresolved: whether calibration helps **continuous EEG→BOLD prediction** on matched full-12/independent-cohort protocols, and what calibration budget/duration is optimal for BOLD-specific transfer; shared vs subject-private variance decomposition.

**Distinct contribution.** A cross-modal BOLD-specific calibration-budget study with matched readout/adaptation controls, noise-ceiling-normalized effect sizes, objective vs calibration-time vs performance curves, and calibration-only selection; potentially can be an arm of Direction A rather than standalone. Must clearly differentiate from Rest-Tuning/SATTC.

**Smallest decisive experiment.** On the same outer folds, compare population model (no subject data) vs subject-calibrated readout/adaptation using 1–3/10/20–30 min EEG-only calibration, with matched capacity and calibration-only hyperparameter selection, evaluating on held-out participants/scans.

**Required data.** Existing NeuroBOLT training partition for participant-grouped calibration simulation (though no separate held-out subjects beyond 12 outer folds; 5 dev exposed; locked test unavailable); independent cohort strongly preferred.

**Necessary controls.** Population baseline; calibration-only selection; readout/adaptation capacity matching; random/untrained calibration control; timing/nuisance controls; subject-level disjointness; no test leakage.

**Implementation risk.** Medium: calibration pipelines/adaptation methods exist in literature; main risk is novelty preemption and insufficient independent subjects for population-vs-calibration separation. Cross-modal BOLD-specific code must be built/audited.

**Compute requirements.** Moderate CPU/GPU depending on adaptation; frozen calibration readouts CPU; limited adaptation GPU-bounded.

**Potential overlap with ACM MM.** Low for forward prediction; medium if using shared representation alignment/retrieval.

**ICME suitability.** High as a focused empirical study; but likely stronger as a sub-aim/condition in Direction A.

**ICML-level requirements.** Needs a general calibration-scaling principle across tasks/cohorts and adaptation methods, theory/mechanism, and independent validation; generic "calibration helps" is already known.

**Prespecified stopping criteria.** Stop standalone if calibration gains are within noise or fully explained by matched extra data/readout capacity; stop if novelty preemption by Rest-Tuning/SATTC persists or independent-cohort access fails.

---

### Direction C — Representation limitation versus measurement limitation

**Precise research question.** Can we distinguish information that is inaccessible in frozen pretrained EEG representations/readouts from BOLD variation that is fundamentally not recoverable from scalp EEG, using justified reliability/noise-ceiling and confound analyses?

**Closest published prior work.** Noise-ceiling estimators (NeurIPS 2026; warns underestimation and heterogeneous regimes); Antonello et al. (NeurIPS 2023) repeated-stimulus ceilings/long-context artifacts; static-vs-dynamic FC and reliability literature; NeuroSync-Bench preprint nuisance controls; BrainPEC encoded-vs-used erasure.

**Established vs unresolved.** Established: ceiling estimators are biased in heterogeneous/inter-subject regimes; nuisance/shared slow signals can inflate apparent cross-modal prediction; BOLD test-retest/reliability varies by region. Unresolved: what fraction of resting-state EEG→BOLD variance is recoverable at all, and how much frozen EEG FM information is inaccessible vs absent; whether an appropriate ceiling can be estimated from available data without repeated-stimulus designs.

**Distinct contribution.** A careful ceiling/confound-bounded analysis of EEG→BOLD predictability on matched protocols, explicitly separating estimator bias, participant heterogeneity, nuisance/static-state contributions, and model/readout limitations; ideally paired with Direction A's ladder.

**Smallest decisive experiment.** On existing training archives/predictions: compute justified lower/interval noise ceilings appropriate to resting-state/split-half/region reliability (not repeated-stimulus misuse), quantify static/nuisance baselines (training mean, low-frequency drift, motion/physio proxies if available), compare model R²/NMSE against bounds; if unavailable, propose a bounded measurement protocol.

**Required data.** Existing training targets/predictions for initial diagnostics; raw BOLD/confounds/repeat-scan data or new cohort for stronger reliability; NATVIEW/other independent data only with authorization.

**Necessary controls.** Correct estimator selection and intervals; no inappropriate repeated-stimulus assumptions; region/split-half comparison; nuisance/static-state baselines; participant-level uncertainty; no held-out test selection.

**Implementation risk.** Medium: conceptual/statistical risk of invalid ceiling estimation on resting-state segments; available confounds limited (DATASET_QA reports no motion/physio traces).

**Compute requirements.** Low–moderate CPU for existing artifacts; new data/analysis bounded.

**Potential overlap with ACM MM.** Low if focused on EEG→BOLD predictability limits; watch shared reliability/geometry overlap.

**ICME suitability.** Medium–high as a rigorous negative/diagnostic study; could be a standalone ICME paper if ceiling analysis is strong, but data limitations may block strong conclusion.

**ICML-level requirements.** Would require a principled estimator/theory for cross-modal resting-state ceilings or a general decomposition validated across cohorts/modalities; likely beyond current data.

**Prespecified stopping criteria.** Stop if appropriate reliable ceiling data cannot be obtained or if ceiling estimates are too wide/assumption-dependent to change interpretation; do not use unrelated resting segments as repeated stimuli.

---

### Direction D — Privileged fMRI supervision for downstream EEG

**Precise research question.** Can training-time fMRI supervision (continuous BOLD/teacher representations) improve downstream EEG-only representations/tasks even when continuous BOLD reconstruction remains weak?

**Closest published prior work.** BLEND (ICLR 2025) privileged behavior for neural dynamics; MTDP (NeurIPS 2026) multi-teacher distillation into EEG FM; CMD-AD (MICCAI 2026) fMRI-EEG cross-modality distillation for AD with partial code; Band2Net/FRIST preprints (no code) fMRI-privileged EEG decoding; S0/S2D project history (ISRUC provenance/convergence, ERP retention gate failure).

**Established vs unresolved.** Established: privileged/teacher distillation works in adjacent domains; fMRI-privileged EEG classification is conceptually published (though code-incomplete). Unresolved: whether **simultaneous EEG-fMRI BOLD** as a teacher improves EEG-only **BOLD-relevant representations** under a rigorous matched exposure/shift protocol with reproducible downstream tasks; our direct S3 never ran.

**Distinct contribution.** A reproducible, well-controlled simultaneous-BOLD privileged supervision test (matched exposure, aligned vs shifted BOLD teacher, EEG-only teacher, conventional teacher, no fMRI at inference) with downstream tasks that pass provenance/convergence gates. Potential but crowded and high-risk; must differentiate from CMD-AD/Band2Net/FRIST and avoid overclaiming.

**Smallest decisive experiment.** Only after establishing a reliable BOLD proxy/teacher and qualified downstream EEG tasks: matched A1 EEG-only, A2 EEG-derived proxy, A3 static BOLD, A4 shifted BOLD, A5 aligned BOLD, balanced exposure/update budget, downstream subject-macro metric on tasks passing QA/convergence, retention/distortion controls.

**Required data.** Existing paired training data for teacher; downstream EEG datasets with clean provenance and class balance (ISRUC unresolved; ERP CORE P3 failed retention gate; Lee2019 unavailable/large; need new qualified task datasets) and explicit data/ethics approval.

**Necessary controls.** Matched exposure/updates; aligned vs shifted vs static vs EEG-proxy teacher; EEG-only baseline; common support; no fMRI at inference; label-free paired adaptation; convergence verification; nuisance/retention controls.

**Implementation risk.** High: downstream data provenance, convergence, licences, and novelty crowding; prior S2/S2D effort stalled on these issues. Engineering heavy.

**Compute requirements.** High relative to A: new datasets + GPU feature extraction/adaptation; budget unknown until QA; likely several to tens of A6000-hours plus acquisition/processing time.

**Potential overlap with ACM MM.** Low if EEG-only downstream prediction/supervision; ensure no geometry/retrieval overlap.

**ICME suitability.** Medium if a clean task exists; high novelty risk and scope creep. **ICML suitability.** Potential general principle (privileged fMRI teacher value vs observability/reliability) but only if effect is reproducible across tasks and distinguishes synchrony/correspondence, with strong controls; otherwise not ICML-level.

**Prespecified stopping criteria.** Stop before heavy investment if no qualified downstream task with clean provenance/convergence exists; stop if aligned-BOLD teacher does not beat matched static/shifted/EEG-proxy controls by prespecified practical margin on any task family without material loss elsewhere; do not revive old implementation unchanged.

---

## 3. Ranking and recommendation

| Rank | Direction | Scientific fit to D0 evidence | Feasibility with current assets | Novelty risk | ICME fit | ICML potential | Recommendation |
|---|---|---|---|---|---|---|---|
| **1** | **A — Data- and adaptation-dependent cross-modal transfer (refined)** | Highest: directly tests the unresolved explanations C/D/E/B/F/G on the exact task | High for frozen/CPU arms; medium for full-12 supervised/adaptation (needs D1 fidelity gates) | Medium: benchmark-style frozen-vs-adapted claims preempted; open exact EEG→BOLD native-token/adaptation/budget question | **High** | Conditional (needs regime principle + independent validation) | **Primary direction** |
| 2 | C — Representation vs measurement limitation | High as diagnosis; essential evaluation axis | Medium: limited reliability/confound data for resting-state | Medium-low as standalone; often seen as negative/ceiling study | Medium-high | Low without new theory/estimator | **Integrate into A as mandatory controls/aim; consider standalone ICME only if data suffice** |
| 3 | B — Subject-specific cross-modal calibration | Medium: plausible and literature-grounded, but less tied to our observed failure than A/C | Medium: needs enough subjects for population-vs-calibration separation; independent cohort preferred | High: Rest-Tuning/SATTC/Duala preempt generic calibration | Medium-high | Conditional | **Sub-aim/condition of A (calibration budget), not standalone primary** |
| 4 | D — Privileged fMRI supervision | Direct ICML hypothesis untested, but weak fit to current evidence and high feasibility/novelty risk | Low now: no qualified downstream task, prior feasibility failed/stalled | High: CMD-AD/Band2Net/FRIST crowd the space | Medium at best | Conditional | **Defer; revisit only after A/C establish a reliable BOLD signal/task and QA** |

**Recommended single project direction:** **Direction A, refined as a matched diagnostic-and-regime study of when EEG pretraining provides cross-modal BOLD-prediction benefit beyond conventional features and matched scratch training, across adaptation scope and paired-supervision budgets, with mandatory noise-ceiling/confound normalization.** Target **ICME 2027** as a focused empirical/diagnostic paper; aim for **ICML 2027** only if D1–D3 plus independent-cohort validation yields a generalizable quantitative principle/regime map rather than a benchmark-style comparison.

**Why not the alternatives as primary:** Direction C is partly a data-availability/reliability problem and is logically required inside A; Direction B's generic novelty is preempted and is best tested as a calibration-budget condition within A; Direction D requires solving downstream data/provenance/convergence problems and is crowded, and should not be resumed unchanged.

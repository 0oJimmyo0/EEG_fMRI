# D0 — Proposed next research plan (Direction A refined)

**Status:** proposal only. D0 does **not** authorize any experiment in this document. No training, feature regeneration, dataset download, development/locked-test access, or new scientific run is authorized until a separate research-plan decision and verification-gate approval. This plan refines the provisional D1–D4 roadmap from the handoff using D0's recovered historical evidence, retrospective T1 diagnostics and verified literature.

---

## 1. Recommended project and central question

**Recommended primary direction:** Direction A — **Data- and adaptation-dependent cross-modal transfer**, refined so that it is more than another frozen-vs-fine-tuned benchmark.

**Central scientific question.** Under what paired-supervision and adaptation conditions does EEG foundation-model pretraining provide cross-modal BOLD-prediction generalization benefit beyond (i) conventional physiological features and (ii) architecture-matched supervised training from scratch, and how is that benefit explained by representation accessibility, training fidelity/regularization, input preprocessing/scale, available paired supervision (participants vs. recording duration), and the measurable reliability/noise ceiling of the BOLD target?

**Publication target.** ICME 2027 as a focused, rigorous multimodal empirical/diagnostic paper. ICML 2027 only if the study establishes a genuinely generalizable quantitative principle/regime map (e.g., pretraining-benefit transition predicted by adaptation scope × paired-data budget × target reliability/accessibility, validated on an independent cohort and across at least two processing/target conditions) rather than a single-cohort benchmark comparison.

**Non-goals / boundaries.**
- No new architecture. No restart of GCPRA, T1 target-processing sensitivity, or privileged-fMRI S3 unchanged.
- No modification of ACM MM worktree or duplication of its latent geometry/alignment/retrieval/view-selection contribution.
- No development or locked-test signal access without separate explicit approval; primary D1–D3 use training partition only.
- No claim that pre-existing failures prove any broader hypothesis; no claim of ICML novelty from first application alone.

**Working hypotheses / falsifiers.**
- H1 (representation accessibility): pretrained EEG FM representations contain BOLD-predictive information that is accessible via native-token/nonlinear/limited-adaptation readouts even when diluted by pooled linear readouts. Falsified if a matched-capacity readout ladder shows no improvement over pooled linear / band power under fair tuning.
- H2 (paired-data/adaptation dependence): any pretraining benefit increases with paired supervision/adaptation capacity and differs from architecture-matched scratch only under identifiable conditions. Falsified if curves are flat and pretrained ≈ scratch across budgets/methods (or if both plateau near noise ceiling).
- H3 (preprocessing/scale): input harmonization/scale handling materially changes pretraining utility. Falsified if full-12 matched preprocessing/scale comparison leaves rankings/increments unchanged.
- H4 (observability): much of the residual BOLD variance is not recoverable from scalp EEG on this protocol; model performance is near an appropriately estimated ceiling. Evaluated using justified ceiling intervals and confound/nuisance controls; falsified if models remain far below well-estimated ceilings while readout/adaptation changes yield large gains.
- H5 (regularization/readout): global banded-ridge failure was substantially due to unstable/overfit hyperparameter selection or inappropriate readout dims/regularization, not absence of incremental information. Falsified if explicit block-exclusion/target-specific/hierarchical penalties and restricted readouts do not change fusion conclusions.

---

## 2. Refined staged roadmap (proposal; requires separate approval)

### D1 — Supervised capability and baseline fidelity (minimum decisive stage)

**Goal:** establish whether a properly implemented and adequately trained model can learn the fixed EEG→BOLD task, and complete the missing matched reference before interpreting performance or testing new methods.

**Mandatory fidelity preconditions (must pass before interpreting any D1 model performance):**
1. Synthetic known-mapping recovery (linear/nonlinear synthetic target with known signal).
2. Small real-training-subset overfit check (optimization capability only, not generalization).
3. Finite gradients, actual parameter updates, intended trainable-layer masks, correct optimizer groups/learning rates/schedules.
4. Checkpoint save/reload parity and deterministic evaluation where feasible.
5. Correct evaluation metrics/aggregation (participant-macro complete-scan NMSE/r/R²; independent recomputation; no window pseudo-replication).
6. No temporal, participant or target leakage (participant-grouped folds; calibration-only selection; support/edge guards; exact endpoint checks).
7. Source/checkpoint/protocol audit against official references (NeuroBOLT/UnEBOLT/CBraMod/LaBraM official commits/checkpoints; document every deviation).
8. Fresh verification receipts binding code/config/data/weights; any change invalidates dependent receipts.

**D1 arms (same participant folds, scans, support, target definition; training partition only):**

| Arm | Representation / model | Readout / adaptation | Isolates |
|---|---|---|---|
| A0 | Band power (four-bin) | Ridge / conventional reference | Reference predictive signal |
| A1 | Frozen pretrained CBraMod (pooled 800-d) | Linear/Ridge | Current project readout |
| A2 | Frozen pretrained CBraMod (pooled) | Compact nonlinear readout (e.g., MLP/kernel ridge) capacity-matched to A1 selection budget | Pooling vs nonlinear readout at matched capacity |
| A3 | Frozen pretrained CBraMod native spatial-temporal tokens | Existing structured/token readout (position/order-aware, capacity controlled) | Pooled vs native-token accessibility |
| A4 | Pretrained CBraMod limited/parameter-efficient adaptation (e.g., LoRA/adapter) | Matched head | Limited adaptation |
| A5 | Pretrained CBraMod LP-FT (LP-initialized fine-tuning) | Matched head + fine-tune | Distortion/negative-transfer control (LP-FT) |
| A6 | Pretrained CBraMod full fine-tuning | Matched regression head | Full adaptation |
| A7 | Architecture-matched scratch CBraMod supervised training | Same head/readout budget as A1–A6 | Pretraining vs scratch control |
| A8 | Official UnEBOLT full-12 joint-64 release-direct supervised reference (then CBraMod full-12 pretrained/scratch as authorized) | Official recipe + four grouped calibration folds, calibration-only selection/refit | Missing matched supervised reference |

Additional controls per arm: band-power and covariance baselines, random-init/random-feature control (at least one verified seed, ideally multiple seeds where feasible), timing/nuisance controls, feature-scale/preprocessing audit, capacity/parameter/update accounting, calibration-only checkpoint selection, and same-support scoring.

**Primary D1 endpoint (proposal):** participant-macro complete-scan normalized MSE (and r/R²) on the existing four outer participant-grouped folds; prespecify a practical improvement threshold (e.g., ≥2% relative NMSE reduction and improvement in ≥9/12 participants for any claim of meaningful gain; thresholds must be fixed before results) plus participant bootstrap/uncertainty with caveats (12 clusters). D1's first purpose is capability/fidelity, not claiming a final win.

**D1 compute/profile:** frozen/readout arms CPU (profile first; T1-E full grid took ~60 CPU-h, so bounded readout diagnostics should be scoped well below that by avoiding full T1 rerun); supervised/adaptation arms GPU, profile one fold/batch first (historical 4-person bridges 0.88–1.12 A6000 GPU-h including preflights/folds; 12-person supervised will be larger; request resources only after profiling). No GPU feature regeneration unless separately authorized. Track actual usage.

**D1 stop/go gate:** if fidelity gates fail and cannot be fixed in two bounded attempts → STOP/block. If fidelity passes but all arms (including matched scratch and full fine-tuning) remain at held-out R² ≈ frozen baseline (e.g. ≤.10) with no practical improvement over band power → conclude the fixed task is not usefully learnable by these models on this cohort; do not proceed to architecture sweeps; consider Direction C/negative report or pause. If any arm beats matched controls (band power and scratch) with fair tuning by the prespecified threshold → proceed to D2 (diagnose why/what).

### D2 — Controlled training-recipe and preprocessing diagnosis

Only after D1 establishes fidelity. Bounded, prespecified diagnostics (no unrestricted Cartesian search):

1. **Optimization/regularization:** per-family learning rates/weight decay/warmup/layer decay/adapter scope; equal tuning budget for pretrained vs scratch; diagnose learning curves (train vs validation) and checkpoint selection; avoid forcing identical suboptimal LR on different initializations.
2. **Readout/feature-space regularization:** PCA/PLS/RRR or compact nonlinear readouts at matched capacity; explicit block-exclusion/sparse/hierarchical/target-specific penalties rather than only near-zero Dirichlet weights; report selection stability across outer folds/ROIs; multiple random seeds for random/scratch controls.
3. **Preprocessing/scale audit:** full-12 training-only comparison of release-direct vs centered vs 0.5 Hz high-pass vs centered 1–45 Hz (and official-vs-project feature parity for any re-extracted input); audit pretrained feature raw-scale/standardization effects; verify no leakage.
4. **Target/reliability diagnostics:** justified noise-ceiling/confound analysis (Direction C integrated) using appropriate reliability/split-half/region methods; no repeated-stimulus methods on unrelated resting segments; report raw and ceiling-normalized metrics with intervals, plus static/nuisance baselines.

Required evidence: source-grounded configurations, prespecified candidate sets, learning/validation curves, selection stability, independent replay. Stop/revise criteria: if no bounded recipe yields a stable practical gain over A0/A7 under fair tuning, or if preprocessing effects explain differences without changing pretraining conclusions, report and stop recipe chasing.

### D3 — Paired-data learning curves

After D1/D2 fidelity:
- Matched participant budgets provisionally 3, 6, 9, and full 12 within existing outer-training partitions; use identical participant subsets across model families; prespecified repeated participant draws; fixed outer-held-out participants; matched target definitions/support/metrics; calibration-only nested selection valid at each budget (if 3 participants cannot support inner LOPO selection, report and use a prespecified alternative such as leave-one-scan-out/outer selection design, without leaking held-out participants).
- Report participant count, scan count and recording duration separately; consider scan-duration/time-budget allocation informed by Ooi et al. (Nature 2025) but do not claim a universal scaling law from 3 small budgets.
- Prespecified evaluation: participant-macro NMSE/r/R² with participant-level paired uncertainty; compare pretrained vs scratch vs conventional across budgets; assess whether a quantitative pretraining-benefit transition/regime is supported.
- Stopping: if curves are flat across 3/6/9/12 or gains are fully explained by conventional/scratch/extra data, do not expand to more cohorts; if a stable regime appears, proceed to D4 independent confirmation.

### D4 — Conditional independent-cohort expansion

Only after D1–D3 yield a stable, interpretable result and explicit coordination/governance approval:
- Candidate NATVIEW (`https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI`) or another verified simultaneous EEG–fMRI dataset. Verify acquisition, channel/montage, trigger/timing, target processing, ROI atlas, motion/physio covariates, release terms/license, and overlap with EEG FM pretraining.
- **Separate two questions:** (a) independent-cohort **evaluation** (train on current cohort, test frozen model/pipeline on new cohort under matched preprocessing) vs (b) additional-cohort **training** (cross-cohort learning). Do not conflate them.
- Do not reuse ACM MM reserved NATVIEW evaluation participants or modify its worktree; no new downloads without an explicit coordinated research decision.
- Stopping: if independent cohort is incompatible or unavailable, report single-cohort limitation; do not overclaim generality or force ICML positioning.

---

## 3. Minimal next experimental matrix (proposal)

| Factor | Levels |
|---|---|
| Cohorts | Primary NeuroBOLT training partition (12 participants/15 scans, four outer participant-grouped folds) for D1–D3; independent cohort only D4 |
| Target | Release-direct DiFuMo-64 BOLD; primary evaluation common support per protocol; optionally one prespecified alternative operator/target definition only for robustness (not outcome-selected) |
| Representations | Band power; covariance; frozen pretrained CBraMod pooled; frozen pretrained CBraMod native tokens; random/scratch CBraMod; pretrained/scratch LaBraM/UnEBOLT where applicable |
| Readouts/adaptation | Ridge; compact nonlinear; structured native-token; limited/PEFT; LP-FT; full fine-tune; architecture-matched scratch; official UnEBOLT joint64 supervised reference |
| Paired budgets | Full 12 for D1; 3/6/9/12 matched curves for D3 |
| Calibration condition (if included) | 0 vs limited EEG-only/paired calibration as a prespecified D2/D3 condition, not standalone primary |
| Metrics | Participant-macro NMSE (primary), r, raw MSE/R², RMSE, bias, prediction/target variance, calibration slope, per-participant/per-ROI variability, residual spectrum; noise-ceiling intervals/confound baselines where justified |
| Controls | Band power/covariance; architecture-matched random/scratch; random-feature/BrainPEC-style; timing/scan-start; preprocessing/scale; calibration-only checkpoint selection; independent replay; multiple seeds where feasible |

All thresholds, arms, grids, seeds, support, and selection rules must be frozen in a protocol before execution.

---

## 4. Required controls, datasets and computational resources

**Datasets.** Existing authorized NeuroBOLT training role (`dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; 12 participants/15 scans; 26 channels/200 Hz/16 s/TR 2.1 s/64 DiFuMo). No development/locked-test access unless separately approved. Independent cohort only D4 with explicit governance.

**Required controls.** (i) Pretrained vs architecture-matched random/scratch with fair per-family tuning; (ii) conventional band power/covariance; (iii) matched readout capacity across pooled/native-token/nonlinear comparisons; (iv) matched training partitions, support and calibration-only checkpoint selection; (v) timing/nuisance/static baselines; (vi) preprocessing/scale audit; (vii) noise-ceiling/uncertainty with appropriate estimator; (viii) independent metric/candidate replay and leakage checks; (ix) selection stability across outer folds; (x) multiple random seeds for random/scratch claims.

**Compute.** CPU-first for readout/regularization/retrospective diagnostics; GPU only for supervised/adaptation arms after profiling one batch/fold. Historical anchors: T1-E ~60 consumed CPU-hours for the full frozen grid; 4-person supervised bridges ~0.9–1.1 A6000 GPU-h per model family including preflights/folds; full-12 joint64 supervised likely more, bounded and profiled before scaling. Expanded resource authorization allows justified CPU/GPU use under scheduler/permission policies, but D0 authorizes none of it. Track actual allocations; isolate new dependencies/environments; no modification of shared environments.

---

## 5. Verification gates and scientific stopping criteria

**Verification gates (mandatory per stage/change):** protocol/provenance freeze (config/code/data/weights hashes); fail-closed access/role checks; source parity vs official implementations; synthetic known-mapping and subset-overfit checks; gradient/parameter/optimizer/trainable-mask evidence; checkpoint reload parity; independent metric/candidate replay; exact endpoint/leakage checks; resource accounting; fresh receipt after any change (invalidating stale receipts). Use the installed `source-driven-development`, `verification-before-completion` and `systematic-debugging` skills throughout.

**Scientific stopping criteria (prespecified before execution):**
- **D1:** stop if fidelity fails; stop/report if full-12 supervised/readout ladder cannot beat band power and matched scratch by the prespecified practical margin (e.g. ≥2% relative NMSE and ≥9/12 participants) with fair tuning.
- **D2:** stop recipe/search if bounded, prespecified tuning produces no stable gain across folds or if gains are explained by conventional/scratch/preprocessing/selection instability. Do not run unrestricted searches or chase cutoffs.
- **D3:** stop expansion if matched-budget curves are flat/no practical benefit or if nested selection is invalid at low budgets; do not claim universal scaling.
- **D4:** stop if independent cohort inaccessible/incompatible; report single-cohort limitation; do not overclaim cross-cohort generality or force ICML.
- **Global:** if a confirmed implementation/protocol error invalidates an experiment, correct and re-verify before interpretation; do not reinterpret failed screens post hoc. Preserve all failed artifacts and decisions.

---

## 6. Explicit D1 recommendation

**Recommendation: GO for D1 only, conditional on separate authorization and passing mandatory fidelity gates.**

Rationale: D0 shows the project's central questions are unresolved for identifiable, testable reasons — the full-12 joint-64 supervised reference was never run, all frozen probes used pooled linear readouts in a heavy-shrinkage regime, banded-ridge fusion selection was unstable, preprocessing/scale was not audited at full 12, and no reliability/noise-ceiling or matched-budget curves exist — while the verified literature makes frozen-linear weakness unsurprising but does not settle EEG→BOLD representation accessibility/adaptation conditions. D1 directly distinguishes implementation/training/readout limitations from genuine absence of predictive information using existing data and bounded compute. It should **not** be expanded automatically: D2–D4 and any GPU training require a subsequent research-plan decision, explicit authorizations, fresh verification gates, and adherence to the stopping criteria above.

**Outstanding uncertainties requiring review before D1 execution:**
1. Which exact supervised model(s) (official UnEBOLT joint64 first vs CBraMod adaptation ladder) to prioritize, and whether README-compatible environments can be provided (NeuroBOLT F1a environment was blocked by ACCRE manylinux policy) or whether an approved compatibility deviation is granted.
2. Whether self-supervised/pretrained feature extraction at harmonized preprocessing or multiple random seeds is authorized (GPU/data scope), or whether D1 must stay strictly within existing caches.
3. Availability/terms/overlap of an independent simultaneous EEG-fMRI cohort (NATVIEW or other) and coordination with ACM MM reserved subjects.
4. Exact prespecified practical thresholds, participant-budget definitions and acceptable uncertainty for 12 participant clusters.
5. Whether a justified noise-ceiling/reliability analysis is feasible with available resting-state data without inappropriate repeated-stimulus assumptions.
6. Scope of any downstream/privileged-fMRI revisit (currently deferred) and novelty positioning against recent 2026 code releases (UniEFS/NVCode/NeuroSync-Bench/NEST etc.).
7. Compute/dependency/storage approvals and allocation tracking for GPU arms.

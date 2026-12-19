# Two-track publication roadmap (proposed, 2026-12-11)

> **R0 historical label (2026-12-18):** Historical planning/deadline text, not
> current authorization or verified venue scope. See `../CURRENT_STAGE.md`,
> `../PROJECT_SCOPE.md`, `../docs/CROSS_PROJECT_BOUNDARY.md`; do not execute
> jobs from this historical file.

**Sequential baseline-first policy:** [BASELINE_FIRST_WORKFLOW.md](BASELINE_FIRST_WORKFLOW.md) controls both papers. The current batch is NeuroBOLT reproduction/bridge only; complete and review each reference before the next, then freeze matched comparisons, diagnose, change one model component, pilot, and scale conditionally. Earlier calendar items are planning windows, not authorization to execute all experiments simultaneously.

**Positioning first:** [ICME_POSITIONING.md](ICME_POSITIONING.md) is the active scientific claim/evidence gate; [ACMMM_POSITIONING.md](ACMMM_POSITIONING.md) defines the separate, deferred paper. The Dec 13 positioning gate precedes experimental expansion. Do not increase experiment count at the expense of a compelling research question.

This plan follows Stage D and the [baseline fidelity gate](BASELINE_FIDELITY.md). It does not authorize unlocking the five test participants, changing the historical calibration budget, or starting new experiments. All dates below except official conference dates are internal planning targets.

## Conference constraints

- [ICME 2027 dates](https://2027.ieeeicme.org/about/important-dates): regular paper deadline December 30, 2026 (official CFP and website timezone wording differ; confirm CMT, target Dec 29 internally); notification March 24, 2027. [Instructions](https://2027.ieeeicme.org/authors/initial-author-instructions): six pages including references, double blind, no significantly overlapping submission under review elsewhere.
- [ACM MM 2027](https://2027.acmmm.org/): November 8–12, Hong Kong. Submission deadline not yet announced; plan for an April deadline. [2026 author instructions](https://2026.acmmm.org/site/author-instructions.html) prohibit substantial overlap with published or concurrently reviewed work. Recheck 2027 rules when available.

## Paper A — ICME (conditional submission)

**Active experiment specification:** [ICME_EXPERIMENT_PLAN.md](ICME_EXPERIMENT_PLAN.md). Expand the empirical contribution to preprocessing × pretraining interactions, matched calibration curves, temporal specificity and complementary features; one optional preprocessing-consistency readout is gated against existing controls. This specification supersedes the earlier narrower experimental description; calendar and publication separation remain.

Working title: **Do EEG Foundation Models Transfer Across Modalities? A Data-Efficient Study of EEG-to-fMRI Prediction**.

Question: under matched held-out-subject calibration, does unimodal pretraining reduce paired supervision for continuous BOLD prediction, and how does input compatibility condition that advantage?

Existing evidence: Stage D release-direct vs centered 1–45 Hz contextual LaBraM 0.190 vs 0.267 development ROI r; band power 0.258; large spectral-contextual fusion 0.276. Five repeatedly consulted development participants; no definitive test results. Preprocessing is a familiar technique, not a novel algorithm. Contribution must be a systematic, reproducible, generalizable empirical result, not a single tuning improvement. Related novelty threats include NeuroBOLT and the newly released NeuroSync-Bench (arXiv:2612.10634). Do not claim to introduce EEG-fMRI benchmarking.

### ICME calendar

| Internal dates | Work and deliverables |
|---|---|
| Dec 11–13 | Freeze paper question, review closest literature, verify full NeuroBOLT paper and code, lock metrics/target definitions. E0 fixed reference replay; centering-only versus filtering factorial if feasible; simple 1,320-d fusion. Start manuscript outline and external data access smoke test. |
| Dec 14–17 | Official NeuroBOLT and task-fine-tuned LaBraM smoke test on one shared ROI, then original representative targets and/or matched 64-output adaptation if practical. Add frozen CBraMod using native input handling. Compare identical targets and samples; document original vs modified protocols. Profile first training job. |
| Dec 18–21 | If approved, E1 nested 2/4/8/12 participant calibration budgets from existing train group; matched draws, inner grouped selection, paired subject differences. Repeat preprocessing finding on another backbone. NATVIEW author-preprocessed rest pilot: 1–3 participants for pipeline QA only; use all eligible rest participants with grouped splits if feasible. Extract compatible DiFuMo targets, check timing, motion/physiology availability and model pretraining overlap. |
| Dec 21 | Hard go/no-go review. Require a fair supervised comparator, consistent effect under grouped selection, timing controls, at least one additional backbone and credible independent-cohort evidence for broad claims. If external evidence unavailable, only proceed with narrowly scoped paper if PI agrees contribution is independently sufficient. Otherwise defer to ACM MM. |
| Dec 22–24 | Freeze configurations and evaluation code; only with explicit authorization evaluate the previously locked test subjects once with all prespecified finalists. Report all outcomes; do not tune after test. If authorization unavailable, do not present exploratory dev data as confirmatory evidence. |
| Dec 25–27 | Finish results tables/figures, related work, limitations, six-page draft and internal review. |
| Dec 28–29 | Coauthor approval, anonymization including repo links, ethics/license, overlap checks, formatting and submission buffer. |
| Dec 30 | Official deadline; submit only if evidence and coauthor approval are ready. |

### Resource allocation (planning, not measured)

- First 2 A6000 GPU-hours for baseline smoke and profiling; expand only after verified throughput. Suggested overall cap 24–40 aggregate GPU-hours for ICME if approved (supervised baselines 16–28; second frozen encoder/external extraction 4–8; repeats/contingency 4). CPU for ridge, grouped selection, learning curves, statistics. Run independent GPU jobs, not distributed training; do not assume GPUs continuously available.
- Human work priority: baseline fidelity and protocol (35%), external validation/second backbone (30%), manuscript/figures (25%), contingency (10%). Start manuscript concurrently, leave time for exams/holidays/coauthor review.
- Minimum table: spectral, frozen LaBraM, frozen CBraMod, simple fusion, supervised LaBraM, NeuroBOLT. Native paper scores separate. Report preprocessing effect, both R² references, ROI r, RMSE, timing controls, subject-level uncertainty, resource use. Same-run retrieval secondary only.
- Do not use task-trained checkpoints with unknown cohort overlap. Never run an upstream test-each-epoch loop on locked participants.
- Stage C/E2 LeJEPA recovery, large LEMON expansion, UBM fMRI and third modality are not on ICME critical path.

## Paper B — ACM MM (independent contribution)

Working title: **Pair-Efficient Alignment of Neural Foundation Representations under Modality-Specific Observability**. Deferred until ICME decision; see dedicated positioning document.

Question: can independently trained or unified neural foundation encoders acquire transferable cross-modal geometry with limited paired calibration, preserving complementary information and outperforming strong fixed and paired learning controls? Must be a distinct methodological or scientific contribution, not Paper A with more datasets.

### ACM MM schedule (April deadline provisional; adjust when announced)

- January 1–15: reuse frozen ICME protocol as infrastructure. Verify native UBM EEG/fMRI processors, compatible CIFTI inputs (CineBrain one participant smoke), or another compatible fMRI foundation anchor. Audit released checkpoint provenance. Reuse NATVIEW preprocessing for resting and audiovisual conditions. Review BrainFLORA, Brain-OF, NeuroSync-Bench, Platonic Reasoning and semi-supervised EEG-fMRI alignment for novelty.
- January 16–February 5: harmonized Stage E2 check; compare external PCA, augmentation averaging, rank-matched controls, generic and physiology-aware LeJEPA with identical data, native reference map and view-selection procedure. Test actual frozen EEG/fMRI anchor correspondence, not only ROI prediction. If needed, one independent EEG scaling experiment, fixed paired budget; no unlimited architecture search.
- February 6–20: if warranted, design one new mechanism (e.g., constrained information-preserving view selection and residual shared/private representation, with explicit fixed physiological control). Candidate, not established novelty. Compare against CCA/reduced-rank, paired contrastive, strong supervised transfer, fixed spectral/fusion and matched generic SSL. Count view selection and calibration pairs. If no gain or clear new insight, pivot to a rigorous cross-modal representation study or defer.
- February 21–March 15: independent paired cohorts, frozen backbone generalization, both-direction same-run retrieval, cross-device decoder transfer or fixed-target prediction, paired learning curves, stimulus-only/motion/physiology controls where available. Naturalistic video evaluation should demonstrate actual multimedia relevance; distinguish same-stimulus shortcuts from neural correspondence. Avoid unsupported fMRI reconstruction claims.
- March 16–25: freeze method and protocol; finalize independent validation, ablations and statistical analysis; assess ICME decision March 24. Separate scientific claims and results from Paper A.
- March 26–submission: write/review paper, verify current ACM MM CFP and overlap/anonymity rules. Do not submit if substantially overlapping ICME work is still under review or accepted; cite and disclose related work as required.

Suggested post-ICME planning compute: 100–200 aggregate A6000 GPU-hours conditional on pilot throughput and new-method gate (frozen features 30–60, learning 30–60, baselines/replication 30–60, remainder contingency); use cached features and independent jobs. CPU/storage/data preparation are separate bottlenecks.

## Paper separation / decision policy

Paper A owns regression preprocessing, temporal pooling and calibration sensitivity; Paper B owns independently learned cross-modal geometry, new alignment mechanism, retrieval/transfer, and independent validation of that mechanism. Shared code, data sources, fixed baselines and background are legitimate with attribution, but not duplicate primary results/claims. Paper B must stand alone even if Paper A is removed. Do not republish the ICME primary table/figures or simply add UBM and more samples to an otherwise identical paper. If Paper A is rejected, combine the work into one substantially stronger ACM MM submission only after ICME review ends. If Paper A is accepted, cite it and clearly differentiate new research. A fixed percentage of new text does not guarantee originality. Avoid salami slicing.

All completed public-safe code, aggregate results, and roadmap changes should be synced to GitHub; raw data, private paths, participant identities, logs, weights and individual predictions remain local. The repo is public: do not link identifiable project pages in anonymous submissions. All experiments in this document are proposals, not completed work.

# ICME 2027 — pilot-first execution prompt (completed historical pilot)

> **R0 historical label (2026-12-18):** Completed historical pilot prompt; do
> not rerun. Current scope/authorization: `../PROJECT_SCOPE.md`,
> `../CURRENT_STAGE.md`, `../docs/LEGACY_INDEX.md`.

The pilot is complete at 056470f. Next execution follows [BASELINE_FIRST_WORKFLOW.md](BASELINE_FIRST_WORKFLOW.md), one baseline at a time. Do not rerun the historical instructions below as a new batch.

Start from the latest GitHub main. This is the operational entry point for ICME, not authorization to unlock test subjects or enlarge the paired budget. Read ICME_POSITIONING.md, ICME_EXPERIMENT_PLAN.md, BASELINE_FIDELITY.md, PUBLICATION_ROADMAP.md, ROUND3.md and ROUND4.md. Preserve prior experiment artifacts. ACM MM is deferred.

## Objective and motivation

Paper question: Do unimodally pretrained EEG representations reduce paired supervision for continuous BOLD prediction, and how does input compatibility condition that advantage? The broader multimedia problem is transferring representation knowledge between heterogeneous sensors when synchronized data are scarce. Do not frame this as simply improving a bandpass filter, replacing fMRI, or proving Platonic alignment.

Stage D exploratory result: frozen LaBraM ROI r rises 0.190 to 0.267 with centered 1–45 Hz, band power stays ~0.258; regional-time pooling 0.268, large fusion 0.276. These numbers were selected on the same five development participants; they are not confirmatory and may change with grouped selection. The consistency readout is optional and unvalidated.

The decisive pilot tests whether there is an actual pretraining effect, whether preprocessing changes that effect, and whether frozen transfer is competitive with task-specific learning at the same paired budget. No result is assumed.

## Mandatory constraints

- Keep the original 12 train / 5 dev / 5 locked test split and three historical four-person calibration draws (seeds 42,43,44). Do not read, download, extract, score or tune on the eight locked test runs. Only use the authorized train/dev scans, and for pilot calibration only the specified four subjects per draw. No new paired budget, external dataset processing beyond already authorized access/metadata checks, or final test until approval. A separate later authorization is required even if the pilot passes.
- Reuse project-local venv, checkpoints and audited Stage D caches; no changes to shared environment/source datasets/upstream repos. Pin exact source/weights and hashes; no task-trained checkpoint unless disjointness verified. Use single A6000 jobs; parallel independent work only if resources available. Proposed pilot cap 3 aggregate allocated GPU-hours (1 extraction, 2 supervised smoke), CPU ridge/analysis. Profile one batch; stop/cut optional work if cap threatened. Target 1–2 working days of pilot effort, not measured elapsed time.
- Keep all private logs, manifests, data, per-participant outcomes and weights in a new ignored .work/runs/icme-pilot-v1. Use existing protocol guards. No identifiers or private paths in public reports. Commit public-safe source, tests, configs and reports to GitHub after each milestone; check git diff and preserve local user edits. Do not force push.
- No LeJEPA tuning, UBM-fMRI, new alignment architecture or exhaustive sweep. Stop after a signed pilot decision report; scale only after approval.

## P0 — Positioning and protocol gate (CPU)

1. Review exact methods, datasets, metrics, budgets and released code of NeuroBOLT, UnEBOLT, MARBLE, NeuroSync-Bench and recent low-pair EEG-fMRI work. Record links, paper sections, overlap, availability and blockers. NeuroSync-Bench already evaluates retrieval and frozen models; UnEBOLT/MARBLE address efficient multi-region translation. Do not claim first benchmark, first fusion, first preprocessing analysis, or first low-pair method without evidence. State what our continuous prediction, pretraining interaction and calibration curves would add. If nearest work already answers the question, stop and revise the positioning rather than run more experiments.
2. Verify current Git SHA, existing audit, source/caches, expected token/ROI ordering, scan fingerprints and package versions. Reproduce historical Stage D results within declared numerical tolerance (record rounding and selection protocol). Do not silently replace their historical development-selected hyperparameters.
3. Freeze new primary protocol: same 64 DiFuMo ROI release-direct targets, same physical 16-second history and paired samples; fixed preprocessing modes and random seeds; correlation primary, evaluation-mean R², calibration-mean skill, RMSE, prediction/target SD ratio, signed and absolute ROI bias mandatory. Same-run retrieval secondary; use existing fixed candidates and timing controls. Participant-macro aggregation (within run ROI mean, within participant run mean, then participant mean); repeated draws summarized separately. No independent-window significance.
4. Implement grouped leave-one-calibration-participant-out hyperparameter selection inside each four-person draw. Refit scaler, PCA, ridge, block weights and any learned preprocessing inside each inner fold; select hyperparameters from inner validation only and refit on four subjects. Evaluation on the five dev subjects is exploratory only; never use their scores to choose alpha, checkpoint or preprocessing per subject. Keep selection objective fixed (primary r; report separate R²-selected sensitivity). Use the same normalized ridge grid for all. Predeclare any fixed fallback if tuning unstable. Record participant/minute exposure across draws, selection and historical access.
5. Add tests: fold disjointness, split guard including unauthorized scans, feature/frame equality, preprocessing parity, random/pretrained dimensions and no accidental loaded weights, sklearn ridge equivalence, metrics, constant targets, retrieval ties and timing-mask equality. Check existing tests before adding duplicate ones. Offline continuous zero-phase filtering and inclusive epoch centering imply retrospective association, not causal forecasting.

Deliver public-safe ICME_PILOT_PROTOCOL.md (novelty matrix, immutable protocol and run plan). If data provenance or core question fails, stop.

## P1 — Minimum decisive factorial (reuse caches, frozen encoders)

Use exactly the existing three four-person draws and five dev participants. Start LaBraM with two preprocessing arms, release-direct (R) and centered 1–45 Hz (C); evaluate pretrained (PT) versus full random initialization (RAND). Use identical encoder architecture, input scaling, context, native token selection, output dimension, pooling and regression. All parameters randomly initialized using the architecture's normal initialization (including token and position parameters as applicable); verify no pretrained tensor copied or silently loaded. Frozen random features are not supervised training from scratch.

Minimum table for each draw: B0 four-bin band power R/C, B1 LaBraM PT-R, B2 PT-C, B3 RAND-R, B4 RAND-C. Start one random seed for QA; confirm with three fixed seeds (e.g. 17, 29, 43) before claiming an initialization interaction; same seed per paired preprocessing arm. Existing PT caches may be reused only when provenance and inputs match exactly. Use raw/downsampled EEG ridge if cheap as an additional nonlearned control. Fit readouts identically; report full dimension and effective rank. Record model/checkpoint and seed; verify frozen parameters unchanged.

If valid, add centering-only and 1–45 Hz-only for pretrained and random LaBraM, forming 2 × 2 filtering/centering factorial. Keep Stage D's upstream 0.5 Hz high-pass + centering as an author-style sensitivity reference. No cutoff sweep. If compute is constrained, report the two-arm comparison as a joint preprocessing effect only.

Run CBraMod PT/RAND with R/C on the same authorized samples. Reuse existing checkpoint/native code. Verify channel order, supported electrodes, native patch length/context, units, positional embeddings and returned token ordering. Preserve equivalent 16-s physical support (native chunks if required), do not silently reshape EEG or call chunked context identical to full joint attention. Compare PT/RAND within each backbone with matched pooling/dimensions. A common-montage sensitivity is required if montage differs for cross-backbone comparison; do not equate hidden widths between models without dimension-matched sensitivity. If CBraMod compatibility fails, report exact blocker, do not fabricate results.

Compute for every participant/draw:
- PT advantage in each preprocessing arm: A_R = r(PT,R)-r(RAND,R); A_C = r(PT,C)-r(RAND,C).
- Interaction I = A_C-A_R. Also report PT-C minus matched band power and raw reference; a positive PT-minus-random score alone does not establish practical data efficiency.
- Preprocessing gain in each initialization and matched spectral control. Average random seed results before participant-level differences, keep draw and seed variability separate.
- Report raw means, per-participant paired differences privately, win counts and descriptive participant-clustered bootstrap intervals; preserve all draw measurements per participant in a resampled cluster. Five participants cannot support strong inferential claims. No selecting the best random seed.
- Repeat timing controls for finalists (within-run circular training shifts ±60/±120 frames, nonwrapping evaluation lags ±30 on common support); verify aligned minus strongest control. Missing motion/cardiorespiratory controls must be explicit.

## P2 — Faithful supervised baseline feasibility in parallel

Read full original NeuroBOLT paper and verify exact architecture, input preprocessing, target transforms, split and paper vs code training settings. Use official upstream code and generic LaBraM checkpoint, not unknown task-trained weights. Verify modern UnEBOLT/MARBLE source availability and relevance; do not implement new architecture from a vague description. Pin revisions, isolate incompatible dependencies.

Smoke-test original NeuroBOLT and supervised LaBraM regression head/full fine-tuning on a single prespecified ROI (Thalamus if exact column verified), one historical calibration draw. Use the same release-direct targets and windows for matched comparison, grouped inner calibration validation for model selection, no upstream per-epoch test evaluation. Verify output shape, finite gradients, loss reduction, genuine weight updates, checkpoint loading and deterministic held-out evaluation. Profile throughput and estimate total cost for multiple draws/ROIs. A shortened training run is a smoke test, not a fair final competitor. Do not compare a one-ROI model to 64-ROI averages. If full smoke schedule exceeds cap, run a minimal verified batch/epoch test and report incomplete comparator.

For publication-scale evaluation, plan original seven signals (compare all methods on the same seven) or a documented joint-64 adaptation using official support if available. Native target-normalized original scores are a separate track; do not mix them with matched release-direct R². Add one modern joint-output comparator if feasible. Reuse one authorized supervised smoke cohort only, do not add subjects.

## P3 — Optional candidate readout (CPU only, time-box)

Run only after P1 results exist, and only if input sensitivity warrants a robustness method. Compare the same contextual representation under upstream-centered and common-centered preprocessing, same scaler fitted on reference training features, same paired rows. Model Y = XW + b; penalty L = ||Y-XW-b||²/n + lambda||W||² + gamma||DW||²/m, where D is row-wise feature difference between aligned preprocessing views transformed by the same reference scaler. Keep uncentered differences; fit intercept from reference features/targets. Gamma=0 must reproduce ridge. Use stable solve and test gradients/closed-form on synthetic data. Optional fusion block penalties are prespecified. Compare ridge, feature averaging, stacked-view supervised ridge, banded ridge (if fusion), and consistency penalty. Note the exact two-view identity: mean squared loss across two views equals squared loss on their average plus one-quarter squared difference of their predictions. Thus symmetric stacked training is itself a special consistency penalty; novelty cannot be claimed for this identity or regularization math.

Use identical paired calibration folds, weights and small prespecified hyperparameter grid; no dev-based tuning. Evaluate clean/reference, alternate and per-participant worst-view r/R²; compare all on identical windows, common and native preprocessing arms separately. If candidate does not beat simple controls, drop it; no architecture search.

## P4 — Feasibility of independent validation (parallel, metadata-first)

Check NATVIEW processed EEG/fMRI availability, exact compatible derivatives, atlas mapping, timing, license, confound variables, available rest runs, storage requirements and independent subject overlap. If authorized, QA 1–3 participants only, never interpret this as replication. If access fails, evaluate ds002739 derivative availability as backup. Check whether current NeuroSync-Bench pipeline can reduce preprocessing work. No full raw MRI pipeline before deadline. Do not claim completed external validation unless actual eligible cohort-level grouped evaluation exists.

## P5 — Decision gate (stop here)

Produce one compact main table with methods/preprocessing/init, r, both R² references, RMSE, SD ratio, effective rank, parameters, paired participants/minutes, GPU time, matched timing margin and private paired differences. Produce a factorial interaction plot, participant consistency plot and comparator fidelity matrix, plus projected scale-up cost. Report all planned arms, including failed/incomplete. A pilot is not a paper acceptance gate.

Use practical exploratory thresholds, declared before rerun (not hypothesis-test significance):
- Signal QC: aligned r exceeds strongest prespecified timing control by >=0.02 on each historical draw for finalists; no cache/split error. If not, stop/debug.
- Scientific promise: |I| >=0.02 absolute ROI r on at least one backbone, sign consistent across >=4/5 development participants (mean across draws/seeds) and corroborating direction on second backbone, or an equally clear reproducible pretraining advantage with explicit preprocessing-independent positioning. Require substantive scope beyond existing literature. If only one backbone supports interaction, label encoder-specific and seek independent replication; do not generalize. Report negative interactions too, do not cherry-pick direction.
- Practical promise: strongest pretrained readout competitive with spectral baseline (e.g. no more than 0.02 r below it, and comparable or better squared error) or clear reproducible advantage over matched controls. This is a screening criterion, not formal noninferiority; no sample-efficiency claim at a single budget. Supervised feasibility verified; report smoke results separately.
- Method promise (optional): improve mean worst-view r by >=0.02 versus strongest simple robustness control, positive differences for >=4/5, reference r degradation <=0.01, and no material R² loss (predeclare tolerance 0.01). Do not conflate nominal consistency with prediction improvement.
- If no interaction/benefit and results merely reproduce known limitations, revise or stop; do not expand by default. A robust negative effect can motivate a narrow empirical paper only if novelty and independent evidence justify it.
- Decision labels: GO (specific claim warrants approved scale-up); CONDITIONAL GO (named missing comparator/replication); PIVOT (change research claim before further experiments); STOP (no defensible contribution or infeasible). Every decision must state why readers care and what experiment would falsify it.

Save public-safe pilot/ICME_PILOT_REPORT.md, immutable configs, validated scripts/tests and results summary. Private participant-level results and logs remain .work. Update FAST_TRACK, commit and sync. Do not automatically initiate Phase II.

## Conditional Phase II — publication-scale experiments (after explicit approval)

1. Complete only supported factorial contrasts, second backbone and full matched supervised comparisons; retain nonlearned/random baselines and modern comparator if feasible.
2. Run paired participant learning curves at 2/4/8/12 using nested matched subsets of original training subjects. Target ~10 unique draws where possible; 12 has one subset. For 2 subjects predeclare fixed regularization or grouped fallback. Use identical targets, budget, feature scaling and fold-local selection; keep pretraining exposure fixed. Expensive supervised models at least 4/12 where feasible. Do not interpret number of windows as independent people. Quantify accuracy vs actual paired minutes and compute; no inference about sample savings without curves.
3. Replicate main effect on independent paired cohort with eligible participants and verified atlas/time alignment. Distinguish cross-cohort zero-shot from within-cohort recalibration, handle scaling explicitly, use nuisance-only controls where available. A 1–3-person QA is not replication.
4. If candidate method passed, compare all robustness controls and test under held-out preprocessing/independent cohort with fixed protocol. Otherwise drop method. Only add temporal shuffle, layer probes, lag profile and feature complementarity if relevant to main story; no combinatorial sweeps.
5. Dec 21 hard paper decision: novelty, fair baselines, data efficiency, cross-backbone/external evidence, reproducibility, coauthor feasibility. Dec 22–24 freeze configs/code, only upon explicit authorization evaluate locked test once; no tuning afterward. If no authorized test or independent confirmation, label exploratory and consider deferral. Dec 25–29 write and review; official Dec 30 deadline, verify cutoff in CMT. Six pages including references. Proposed overall budget 24–40 aggregate GPU-hours conditional on measured throughput and approval.
6. Main manuscript: motivation and gap, method/protocol, main matched table, preprocessing×pretraining interaction, learning curves/compute, external replication, limitations. Do not claim broad neural specificity, causal forecasting or clinical utility. Preserve distinct ACM MM latent-alignment study; no duplicate contributions.

All thresholds and budgets are proposed practical criteria; no experiments have been completed by writing this plan.

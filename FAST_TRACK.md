**ICML S0R status (Dec 14, 2026):** S0R report recommends *S1-only review/authorization conditionally*; no S1 was run. Corrected skill audit: both local installed copies exactly match all eight committed skill files; no lock edit/reinstall. Official CBraMod checkpoint is present locally at `.work/weights/cbramod/pretrained_weights.pth`, 19,775,842 bytes, expected SHA-256 verified; production model loading is still unverified. Existing verified P0 caches and aligned DiFuMo-64 metadata are available for band power, pretrained/random CBraMod, and LaBraM (21 permitted scans each; S1 must use training rows only). Covariance is not a registered P0 cache, so a complete S1 comparator set needs a verified cache or separate authorization for train-only extraction. FRIST and Band2Net make novelty high-risk; the remaining candidate is incremental downstream value from precise temporal correspondence under matched EEG-only/proxy/state-matched controls. ISRUC provenance and Lee2019 licensing/storage remain downstream blockers. ACM MM remains distinct by endpoint but adjacent; stop for a scope decision if methods converge. See `pilot/icml_privileged/S0R_RESOLUTION_REPORT.md`. No signal/label arrays or checkpoint tensors were loaded; no GPU or locked participants accessed.

# EEG–fMRI pilot

**ICML S1 RQ1 diagnostic (Dec 14, 2026): TECHNICAL VERIFICATION PASSED; SCIENTIFIC DECISION PAUSE.** The CPU-only, training-partition diagnostic used 12 participants, 15 scans and 8,505 aligned EEG–BOLD windows. Adding frozen pretrained CBraMod to band power plus log-covariance reduced participant-macro MSE by 0.75%, below the prespecified 2% screen; it won for 7/12 participants. Both conventional and augmented predictors were timing-sensitive under within-scan ±30-TR shifts, so the result does not isolate a pretrained-specific correspondence effect. No dev/test arrays or GPU were used. Total Slurm allocation including preserved failed attempts was 26m19s; outputs were about 243 MiB. Recommend PAUSE before S2 review. See [S1 report](pilot/icml_privileged/S1_RQ1_REPORT.md), [aggregate summary](pilot/icml_privileged/S1_RESULTS_SUMMARY.json), and [repair ledger](pilot/icml_privileged/S1_REPAIR_LEDGER.md). Skills were applied manually: source-driven-development, systematic-debugging, verification-before-completion.

**F1a NeuroBOLT anchor (Dec 13): BLOCKED at the README environment gate.** Recovery reused the existing prefix and attempted one constrained, binary-only dependency dry run; it made no package changes. ACCRE's injected `_manylinux.py` rejects the public Matplotlib 3.7.5 wheel, and the site wheelhouse lacks that wheel and MNE 1.4.2. ACCRE policy recommends an independent interpreter in Apptainer for this case; Apptainer 1.3.5 is available, but no duplicate image/environment was created pending review of storage and build location. The existing shared `.work/env/local.sh` points to LaBraM, so it must not be used for F1a. No signal loading, GPU work, or training occurred; P0/F0.2 artifacts remain unchanged and test participants remain locked. See [F1a report](pilot/F1_NEUROBOLT_ANCHOR_REPORT.md). Stop for review of the isolated environment route.

**F0.1 audit closeout (Dec 13):** The corrected P0 results are accepted; no P0 experiments were repeated. The scanner now inventories allowlisted patched model checkouts and READMEs, patches, imports and executable dependencies while excluding private data/cache/run trees. Audit receipts hash inputs before/after checks and reject stale dependencies, commands, evidence or unauthorized configurations. The audit suite passes 25 tests; static checks compiled 386 Python files and checked 50 shell/Slurm files. NeuroBOLT's production `main.py` and preflight share a checkpoint loader that compared 219 loaded tensors to the official generic checkpoint and recorded per-block fingerprints. Both NeuroBOLT Slurm launchers require a fresh receipt before output creation or model execution. NeuroBOLT training remains blocked because the local Python 3.11.5 / PyTorch 2.12.1 / CUDA 13.2 environment differs from its README requirements; no environment was changed and no training was run. Official LaBraM and the historical fork produced identical outputs on CPU and A6000 for the tested default feature path, but the fork is source-divergent. Two approved sequential A6000 diagnostics replayed the exact project extractor on authorized calibration windows; historical FP16 cache features still exceed parity tolerance. Their missing checkpoint/source fingerprints prevent attribution. No cached features or accepted P0 results were changed. See [F0.1 closeout](pilot/BASELINE_FIDELITY_AUDIT_REPORT.md#f01-closeout-supplement), [tests](pilot/audit/F0_1_TEST_LOG.md), and [repair ledger](pilot/audit/F0_1_REPAIR_LEDGER.md). Stop for review; no model training or subsequent baseline is authorized by this closeout.

**Public experiment record:** [Experiment artifact index](pilot/EXPERIMENT_ARTIFACT_INDEX.md) links the published reports and aggregates. [F0.1 replay evidence](pilot/audit/evidence/F0_1_GPU_REPLAY_EVIDENCE.md) and its machine-readable metrics/static-audit evidence are committed; scan arrays, participant-keyed outputs, predictions, and checkpoints remain private.

**F0 completed (Dec 13):** [Baseline fidelity audit](pilot/BASELINE_FIDELITY_AUDIT_REPORT.md), [complete script inventory](pilot/audit/SCRIPT_AUDIT_INVENTORY.md), [F0 test log](pilot/audit/F0_TEST_LOG.txt), and [corrected P0 results](pilot/PRIMARY_COHORT_BASELINE_REPORT.md). The mixed pretrained/random CBraMod feature defect is fixed; corrected random-CBraMod participant r is .2599 (the v1 -.0300 row is invalid). Pretrained CBraMod is .2991, band power .2816, and frozen LaBraM .2763. All nonrandom P0 results reproduce. F0.2 now verifies the actual LaBraM feature family consumed by P0 against the official encoder on all 21 permitted scans. Overall paper-baseline fidelity remains partial: exact paper split is blocked by the test lock, NeuroBOLT README/environment and historical checkpoint provenance issues remain open. Five test participants/eight scans remain locked. Stop after F0.2 pending review; no F1, UnEBOLT follow-up, new data, or innovation is authorized.

**F0.2 complete (Dec 13):** [Official LaBraM cache verification](pilot/F0_2_LABRAM_CACHE_REPORT.md), [verified P0 registry](pilot/p0/results/verified-baseline-registry.json), [aggregate replay evidence](pilot/audit/evidence/F0_2_LABRAM_REPLAY_EVIDENCE.json), and [repair ledger](pilot/audit/F0_2_REPAIR_LEDGER.md). The exact Stage D temporal features consumed by corrected P0 matched a replay from official LaBraM commit `c431221e6cfd23dbfa9950e0180682fb322b0548` and checkpoint SHA-256 `7c505838…57c37c` on all 15 training and six development scans (maximum absolute feature error 0). The independent P0 scorer differed by at most `1.67e-16`; sklearn random-ridge predictions differed by at most `3.55e-15`. Existing predictions and P0 results are unchanged. One A6000 used 196 allocated seconds total (`0.0544` GPU-hours), including one 1-second startup failure before data/model access. The five test participants remain locked. Historical unused caches were not reprocessed. Stop for review; no new training or later baseline is authorized.

**Baseline-fidelity freeze (Dec 12; carried forward):** [BASELINE_FIDELITY_GATE.md](pilot/BASELINE_FIDELITY_GATE.md) required the local script/checkpoint/artifact audit, initialized-weight checks and corrected P0. The original NeuroBOLT Appendix D no-additional-filter protocol differs from the released 0.5 Hz high-pass cross-subject loader; exact paper split and task-checkpoint membership remain unresolved. P1/P2/P3, new data and innovation remain blocked; test stays locked.

**P0 repair record:** [Independent source review](pilot/P0_CODE_REVIEW.md) identified the v1 cache dispatch bug. The original v1 result file remains a historical artifact; its random-CBraMod metrics, α, predictions and FC ranking are invalid. Correction-v2 now has a fresh fail-closed receipt, independent sklearn replay, fixed-lag controls, per-ROI temporal variance and static training-FC reference. [Corrected baseline report](pilot/PRIMARY_COHORT_BASELINE_REPORT.md) replaces the invalid aggregate presentation.

**Completed CBraMod batch (Dec 12):** [CBraMod report](pilot/BASELINE_CBRAMOD_REPORT.md) records verified C0–C4 bridge results, independent historical replay and matched complete-scan connectivity metrics. Participant-macro r is .2372 for random-backbone ridge, .2650 for the frozen pretrained encoder with a trained head, .2686 for pretrained full fine-tuning, and .2027 for random-initialized full training. The five-participant development cohort was evaluated; locked test remains closed. Total A6000 allocation was 0.884 GPU-hours of the approved two-hour cap. Stop after this batch pending review.

**Earlier ICME bridges (Dec 12):** NeuroBOLT and UnEBOLT authorized bridges completed; [UnEBOLT report](pilot/BASELINE_UNEBOLT_REPORT.md) at 835157b. Native 64-ROI CBraMod .279 vs UnEBOLT .235; release-direct .269 vs .271 with CBraMod lower MSE. Both target protocols separate. Exact paper splits blocked, one calibration draw, no locked test. NeuroBOLT 4/12 diagnostic remains complete; no further scaling now.

**Controlling ICME execution specification (later stages gated):** [ICME_EXECUTION_SPEC.md](pilot/ICME_EXECUTION_SPEC.md). Use sequential approval gates after F0 review. No new access, another model or architectural work is authorized by the completed F0 batch.

**Controlling prompt:** [ICME_VERIFIED_EXECUTION_PROMPT.md](pilot/ICME_VERIFIED_EXECUTION_PROMPT.md), with mandatory independent checks and bounded automatic repairs; [CBRAMOD_BASELINE_PLAN.md](pilot/CBRAMOD_BASELINE_PLAN.md) supplies background. Supervised LaBraM is a separate later batch after review. No new model architecture or larger paired budget is authorized.

**Deferred method hypotheses:** [ICME_INNOVATION_CANDIDATES.md](pilot/ICME_INNOVATION_CANDIDATES.md). Complete and freeze baselines first; diagnose complementary signal, then test one residual or consistency adaptation, not both simultaneously. No authorization to launch new methods.

> **Post-ICME-pilot decision (Dec 11):** [ICME_POST_PILOT_PLAN.md](pilot/ICME_POST_PILOT_PLAN.md) contains the broader baseline bridge context; the new baseline-first workflow controls execution order. Conditional GO for paired-data efficiency, not general preprocessing-by-pretraining interaction. Prioritize the same-cohort paper-protocol baseline bridge before interpreting low supervised scores. Larger calibration budgets, external data processing and final test remain gated. [Pilot report](pilot/ICME_PILOT_REPORT.md).

> **ICME 2027 pilot decision — CONDITIONAL GO for a narrower question.** With four paired calibration participants, frozen CBraMod reached ROI r = 0.275 on centered 1–45 Hz input, versus 0.249 for four-bin band power. Its advantage over architecture-matched random features held across both input conditions. The preprocessing-by-pretraining interaction did not replicate across LaBraM and CBraMod. The [pilot report](pilot/ICME_PILOT_REPORT.md) records the validity checks, comparator feasibility and practical gates. Read the [protocol](pilot/ICME_PILOT_PROTOCOL.md) for reproducibility and the [publication roadmap](pilot/PUBLICATION_ROADMAP.md) for conditional planning. Further paired budgets, independent data access and locked evaluation require explicit approval. ACM MM is deferred.


[Stage C v1 results and run instructions](pilot/ROUND3.md) cover the four-participant controlled comparison. [Stage D results](pilot/ROUND4.md) describe the subsequent information-preservation screen. The five NeuroBOLT test participants remain locked. The checklist below records the original pilot plan.

**v0.3 | 2026-12-10 | Target: 3–5 working days, 15–30 aggregate GPU-hours.** Planning targets, not measured runtimes. Two A6000s available. The goal is evidence for a decision, not a complete foundation model. Scale only after the pilot. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for conditional paper-scale work.

## Question

Can physiological-timescale within-EEG predictive view learning improve EEG-to-fMRI prediction with a small paired calibration set, relative to direct alignment, fixed filtering and generic self-supervision? This adapts Platonic Reasoning to neural measurement physics. The pilot uses fixed ROI targets, not an fMRI foundation model; success motivates, but does not prove, general multimodal foundation model alignment.

## 1. Data and upstream setup (day 1)

- [ ] Use existing authorized local data only if native cleaned EEG, synchronized ROI targets and metadata are immediately available. Time-box the audit to half a day; use `audit_paired_npz.py` and inspect provenance. If derived EEG indices are all that is available, do not feed them to LaBraM.
- [ ] Otherwise download [NeuroBOLT](https://huggingface.co/datasets/NeurdyLab/NeuroBOLT) (22 participants, 29 eyes-closed resting scans; author-cleaned 26-channel 200 Hz EEG, DiFuMo-64 plus two global signals, TR 2.1 s). Use all eligible participants after a 2–3 scan smoke test. Check access/license, revision, overlap with local cohorts and EEG backbone pretraining; keep data outside Git.
- [ ] Reuse existing LaBraM environment/checkpoint. Clone only missing dependencies into a sibling folder and pin upstream commits.

```bash
mkdir -p ../eegfmri_upstream
cd ../eegfmri_upstream
git clone --depth 1 https://github.com/soupeeli/NeuroBOLT.git
git clone --depth 1 https://github.com/935963004/LaBraM.git
git clone --depth 1 https://github.com/galilai-group/platonic-reasoning.git
# Set DATA_DIR to approved storage; install huggingface_hub if needed.
hf download NeurdyLab/NeuroBOLT --repo-type dataset --local-dir "$DATA_DIR/neurobolt"
```

| Upstream | Reuse now |
|---|---|
| NeuroBOLT | `fetcher.py`, `dataset_maker/`, example scan splits, data loading/windowing and BOLD prediction evaluation; `making_difumo.py` only for later external data. GPL-3.0: keep as separate dependency; comply with license. |
| LaBraM | Frozen base checkpoint, native channel mapping, preprocessing and token extraction. Reuse installed environment rather than clone/install again. |
| Platonic Reasoning | `train.py`, `platonic/`, `platonic_reasoning/`, docs/tests: inspect view selection, latent predictive training and linear mapping; port only necessary components. No text decoder or full text environment. |
| [FewShotKDVigilance](https://github.com/neurdylab/FewShotKDVigilance) | Only if needed to interpret local exports. |

- [ ] Run the NeuroBOLT loader on one scan, retain paired .set/.fdt files and use trusted publisher .pkl files only in isolated environment; convert to non-executable arrays. Confirm channel names/units, TR, timestamps, discarded samples, ROI ordering, existing filtering, artifact-removal provenance and no double lag. Follow NeuroBOLT's documented 16-s EEG-before-BOLD convention initially; do not redo scanner correction, fMRI registration or ROI extraction when derivatives are valid.
- [ ] Freeze grouped 12 train / 5 development / 5 test participants if 22 eligible; adjust counts to actual participants, not scans. Group repeated runs together. Fit all learned normalization and calibration on train only; keep development for method selection and keep the test cohort locked.
- [ ] Choose 5–10 h of existing compatible unpaired EEG, with evaluation participants/recordings excluded. If unavailable, use training-subject EEG with fMRI hidden for a smoke test only; obtain independent unpaired data before asserting external-data transfer.

**Deliverable:** verified sample pairs, split manifest (private), dataset/checkpoint versions, and timing checks. No raw data or identifiers in public Git.

## 2. Cache once; cheap falsification first (days 1–2)

- [ ] Extract frozen LaBraM temporal embeddings once from native 1-s patches, pool across valid channels, retain time indices, and form 16-s sequences matching each BOLD target. Verify patch/token dimensions with actual code. Cache FP16 on disk. For band-power features use the same EEG support.
- [ ] Use only 64 fixed ROI columns as primary target; exclude two global signals from aggregate primary metric (optional separately). Preserve author preprocessing; document any additional scaling.
- [ ] Primary: predict BOLD ROI vector at TR using EEG history, with exactly the same target and receptive field for every method. Secondary: same-run matching with fixed candidate counts, excluding overlapping effective signal support and near-time negatives. Preprocessed BOLD is low-pass filtered; account for autocorrelation, report unknown filter support, do not claim causal forecasting.
- [ ] Run B0 log-band-power + ridge, B1 frozen LaBraM pooled + ridge, B2 fixed physiological-timescale pooling of the same tokens + ridge. Compare matched temporal context, train-only scaling and same tuning budget. Include temporally shuffled/circular-shifted targets with sufficiently large offsets, far-lag controls and nuisance-only baseline if available.
- [ ] Score development participants: mean per-subject per-ROI Pearson r (primary), out-of-sample R² and retrieval AUROC/Recall@1 (secondary). Record compute. Compare per-subject results, not independently sampled windows.

**Gate 1:** Is there stable above-shuffle time-specific signal on development participants? If not, inspect timing, artifacts, context and targets; do not add a neural network blindly. If band power beats LaBraM, keep it as a strong baseline; do not automatically discard the idea. Fixed pooling improvement alone is not evidence of view learning.

## 3. One small learning experiment (days 2–4)

Use identical frozen tokens, target dimensions, trainable adapter capacity (<1M target), unpaired examples, optimizer/steps, temporal support and paired subjects. Keep fMRI out of adapter training.

Concrete first view test (not an established optimal HRF): group the 16 one-second EEG tokens into four 4-s bins. Generic view retains 8 randomly sampled tokens; physiology-timescale view retains 2 randomly sampled tokens per bin. Both preserve timestamps and the same number of visible tokens. Sample two views of each type. The structured view preserves coverage of slow dynamics while varying local observations. Compare to fixed four-bin pooling without training; the 4-s choice is an initial hypothesis, not a physiological law.

- [ ] B3 direct paired capacity-matched MLP (strong nonlinear control).
- [ ] V1 generic random-masking predictive adapter; predict fixed frozen full-window teacher summaries (e.g. four bin means). Fixed nonconstant targets avoid a jointly trainable collapsed teacher. Use same architecture for V2.
- [ ] V2 temporal-coverage-preserving predictive adapter as above. If using original JEPA implementation instead, match its predictor/target and anti-collapse safeguards in both arms.
- [ ] Verify both variants train, nontrivial embedding variance and held-out unimodal prediction loss; at inference use identical full-window input and pooling. Fit identical ridge readouts from adapted embeddings to the fixed BOLD target. Include nonlearned B2 and frozen B1; do not attribute gains to JEPA without these controls.
- [ ] On development, first screen 4 paired training participants (fixed subset); then compare finalists on nested 2/4/8/all training participants if feasible. Use the same calibration subjects for every method; all paired dev used for selecting views/hyperparameters counts toward total budget, reported separately and summed. Keep test locked.
- [ ] No hyperparameter sweep beyond a small shared regularization grid. Compare paired contrastive baseline only if moving to full study (or if needed to resolve a pilot ambiguity).

## 4. Decision (days 4–5)

- [ ] Compare finalists and controls in the same three four-participant development draws. Report participant-paired differences and keep the locked cohort excluded. Treat this screen as exploratory.
- [ ] Produce ONE table: method, pair budget (training + selection participants/minutes), held-out ROI r, R², retrieval, GPU-hours, trainable params. Plot paired-efficiency curves only for finalists. Write a short decision memo: strongest baseline, effect size, consistency, controls, failure modes, next step.

| Result | Action |
|---|---|
| V2 beats generic V1, direct B1/B3 and fixed B2 at matched total paired budget, stable across subjects/seeds and controls | Advance to scale-up; verify independent dataset and fMRI FM anchor |
| V2 ≈ V1 | No physiology-specific evidence; reconsider view construction, test spectral-envelope views with one matched raw-signal extraction |
| B2 ≈ or beats V2 | Prefer simple temporal aggregation; investigate whether learned adaptation is necessary |
| B0 or B3 wins | Revise hypothesis; consider representation limits or more appropriate target rather than architecture stacking |
| All near shifted/noise controls | Stop learning work; debug data or change task/dataset |

A practical internal screening target is improvement of ~0.02 absolute mean ROI r over strongest applicable control at low pair budget, with positive differences for most development participants. This is a practical screen; smaller consistent gains may merit an independent replication, larger noisy gains do not establish success. No nuisance-only data means no strong claim about neural specificity.

## 5. Scale only after gate passes

In priority order; each addition must answer a new research question.

- [ ] Replicate on [NATVIEW](https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html) author-preprocessed derivatives, first 1–3 participants then eligible cohort; reuse [NATVIEW scripts](https://github.com/NathanKlineInstitute/NATVIEW_EEGFMRI) and NeuroBOLT DiFuMo extraction. Validate atlas, timing, filtering, subject independence, motion and physiological controls. Do not download raw data unless required.
- [ ] Clone [UBM](https://github.com/facebookresearch/universal-brain) and test frozen EEG Small/Base as a second backbone. For fMRI use one compatible [CineBrain CIFTI](https://www.modelscope.cn/datasets/Jianxionggao/CineBrain_fMRI_CIFTI) participant with [matching EEG](https://huggingface.co/datasets/Fudan-fMRI/CineBrain). Validate fs_LR 91,282 grayordinates/order and 1 Hz input; no direct ROI-to-UBM substitution. UBM v0.1 is not the flagship paper checkpoint. Audit overlaps.
- [ ] If suitable, compare shared UBM versus independent EEG/fMRI encoders; layer-wise alignment, lag/HRF effects, CCA/reduced-rank anchor selection; preserve original embeddings.
- [ ] Expand paired-budget curves, repeated subject splits, nuisance controls, fixed-target transfer and paired contrastive baselines. Add third modality only if it demonstrates a distinct benefit (not required).
- [ ] Revisit [PROJECT_PLAN.md](PROJECT_PLAN.md) and closest related work for publication-grade claims, including semi-supervised EEG–fMRI translation. ACM MM 2027 remains provisional.

**Pilot compute cap:** 15–30 GPU-hours planned; profile the first scan and adapter run before revising. CPU ridge/band-power; one GPU for frozen extraction and another only if parallel training helps. No distributed training, LoRA, fMRI FM preprocessing, extra modalities or full pretraining until the pilot decision.

**Status (December 11, 2026).** Stage C reached its four-participant decision. The phase LeJEPA projector improved over generic LeJEPA (0.147 vs 0.121) and trailed dimension-matched phase augmentation averaging (0.203), fixed band power (0.258) and spectral–contextual fusion (0.253). Fusion led squared-error performance among the practical full-montage controls. Keep band power and fusion as references, investigate representation limits before further architecture development, and keep the five test participants locked. [Stage C audit and results](pilot/ROUND3.md)

**Stage D decision (December 11, 2026).** Centered 1–45 Hz preprocessing raised four-bin LaBraM from 0.190 to 0.267 ROI r across the same three draws. Region-by-time pooling reached 0.268. Fusion reached 0.276, while the simpler temporal pool led R² under R² selection (0.062). Cross-fitted residuals gave mixed gains. Prioritize reproducible EEG preprocessing and temporal readouts, with fusion and intermediate layers as separate exploratory comparisons. Stop at the four-participant budget and keep the test cohort locked. [Stage D report](pilot/ROUND4.md)

**Proposed next step:** [Stage E — preprocessing-controlled data sensitivity](pilot/STAGE_E_PLAN.md). Stage D remains complete at four participants. Verify fixed references and preprocessing compatibility before reconsidering the Stage C method; any expanded calibration budget is conditional on approval. The test cohort remains locked. Sync completed code and public-safe aggregate reports to GitHub; keep sensitive artifacts local.

**Publication planning (December 11, 2026):** [ICME / ACM MM roadmap](pilot/PUBLICATION_ROADMAP.md). Prioritize the baseline fidelity gate and fixed-reference validation for a conditional ICME submission; use a separate research question for ACM MM. The four-participant budget and locked test-set restrictions remain in effect until explicitly changed.

**ICME experimental priority:** [ICME_EXPERIMENT_PLAN.md](pilot/ICME_EXPERIMENT_PLAN.md) defines four research questions, essential matched comparators, cross-cohort validation and a conditional lightweight consistency readout. Follow its deadline gates; no test access or calibration expansion without explicit approval.

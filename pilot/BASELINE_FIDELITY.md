# Baseline fidelity audit and reproduction gate

**Status:** static audit at `1f7e8dfc74745b52635ccf0c81f2acace1710680`; new comparator runs are proposed, not executed. Complete the gate before claiming that our method beats or fails against published methods. Preserve the five locked test participants and all historical runs. Four paired calibration participants per draw remain the initial budget.

## Distinguish three comparison tracks

1. **Paper-native reproduction:** original architecture, original preprocessing/targets, documented splits, original training schedule and metric aggregation. Do not describe a modified or reduced protocol as an exact reproduction. If original splits touch our locked subjects, defer that reproduction until explicitly authorized, or use a genuinely separate authorized cohort. Never score the locked subjects now.
2. **Matched-budget comparison (primary for this project):** retrain each comparator with the same authorized four calibration participants, identical development participants, targets, timing and evaluation, including separate within-calibration hyperparameter selection. Each model may retain justified native input preprocessing; additionally report a common-passband sensitivity arm. Label changes to output head, training schedule and target scaling. Count pretrained data, trainable parameters and paired selection exposure separately.
3. **Internal ablation:** frozen encoder + ridge, fixed spectral features, PCA, augmentation averaging and our LeJEPA adapter. These valid low-cost controls do not constitute reproduction of the external models.

## B0 — audit source and protocol

- [ ] Record source revisions, checkpoint checksums, all missing/unexpected loading keys, environment versions and exact commands. Reuse the existing project-local environment; isolate old NeuroBOLT dependencies if necessary.
- [ ] Read [NeuroBOLT paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/29c294ddc628c94cd2c636383ef106c1-Paper-Conference.pdf), Table 1, Table 5 and Appendix E; [upstream repository at audited revision](https://github.com/soupeeli/NeuroBOLT/tree/b51b966516a9b0c0a87e6ee6a7b997101a443394). Inspect `main.py`, `engine.py`, `models/model.py`, `models/model_multiscale.py`, `dataset_maker/get_datasets.py`, `dataset_maker/preproc.py`, and example split spreadsheet.
- [ ] Compare original paper vs current code defaults: paper Table 5 reports 30 epochs, AdamW beta (0.9,0.99), peak LR 3e-4, cosine decay, minimum LR 1e-6, 5 warmup epochs, weight decay .05, layer decay .65, drop path .1, inter-subject batch 64. Released main.py defaults to 20 epochs and unspecified Adam betas. Explicitly resolve differences rather than silently taking defaults. Document paper/code architecture and implementation discrepancies, if any.
- [ ] Map six paper ROI labels and global signal to exact released columns; verify which global signal the original pipeline uses. Original paper trains separate models per target. Our main 64-ROI task is a different joint prediction protocol.
- [ ] Verify original intra-scan vs cross-subject splitting, target scaling (run-specific low-pass and centered 95th percentile), epoch centering, filtering, and metric reduction. Do not compare original target-normalized MSE with our release-direct R²/RMSE. Report paper-native normalized-target results as retrospective evaluation, not deployable prediction in original units when held-out BOLD statistics are used.
- [ ] Audit checkpoint provenance and original training membership using [released weights](https://huggingface.co/ssssssup/NeuroBOLT), source docs and manifests. Do not evaluate a task-trained NeuroBOLT checkpoint on our development data unless disjointness from its training data is established. Do not unlock our test set. If provenance is unknown, use official generic LaBraM initialization and retrain on permitted subjects.
- [ ] Upstream main.py can evaluate test during training. Wrap training to omit unauthorized data and avoid test-based model selection; never hand the upstream script the locked scans, even as placeholders. Use a verified authorized calibration-only inner validation strategy and save selected configurations. Keep exact original split spreadsheet separate from the historical project split.

## B1 — minimal supervised reference

- [ ] Reuse NeuroBOLT's actual spectral and spatiotemporal architecture, including its native input/channel handling and MSE training. Verify the model forward shape, gradient flow, checkpoint loading, and input scaling against upstream. Do not call frozen concatenation + ridge NeuroBOLT.
- [ ] Smoke-test one target (e.g. Thalamus, exact label verified) on one historical four-person draw. Evaluate the same target with fixed spectral, frozen contextual, and fixed fusion readouts on identical samples. Use native preprocessing/target conventions for a separate paper-like arm; use identical release-direct targets for project-matched evaluation. Select epochs/hyperparameters within calibration; report objective and split. No development-based checkpoint tuning in this new protocol.
- [ ] Include a task-fine-tuned LaBraM-only baseline, with native supervised regression readout (as opposed to frozen LaBraM + ridge). Use the same initialization, target, splits and comparable tuning budget. If exact original baseline implementation is unavailable, label it a documented reimplementation.
- [ ] If smoke test succeeds, extend to the paper's seven signals on the same authorized splits and compare all methods on those same targets; do not compare this average with a 64-ROI average. If budget permits, add a joint 64-output NeuroBOLT variant as an explicitly adapted model, using the official multi-output support where verified. Keep per-target native and joint versions separate.
- [ ] Report actual parameter counts, train/val data exposure, GPU hours, per-target r and MSE, both R² references under the common target protocol, and patient/participant-level averaging. Start one A6000, profile time/memory; stop at a proposed 2 GPU-hour baseline smoke-test cap unless additional compute is authorized. A partial smoke run is not a reproduction.

## B2 — LaBraM input and readout fidelity

- [ ] Compare the pinned local fork against [official LaBraM](https://github.com/935963004/LaBraM), verify time embeddings, patch-token ordering, scaling, final normalization, and checkpoint weights. Compare frozen outputs on a synthetic batch using the same settings; document intentional differences.
- [ ] Original LaBraM paper uses task-specific fine-tuning, not an EEG-to-BOLD ridge probe. Describe frozen readout as our probe. Add native-supervised adaptation from B1 as the learned comparator.
- [ ] Verify original recommended 0.1–75 Hz preprocessing, notch and 200 Hz resampling against available cleaned EEG bandwidth; do not attempt to restore missing frequencies or blindly apply additional notch filters. Retain our centered 1–45 Hz arm and a justified native arm, same target support.

## B3 — Platonic Reasoning fidelity

[Original paper](https://arxiv.org/html/2611.41696v1), [reference repository](https://github.com/galilai-group/platonic-reasoning/tree/214d2d8e9025b4cea17d89783381f972a8bfdb9d).

- The original EEG application uses frozen CBraMod as EEG anchor and independently trained text JEPA, rather than fMRI values as anchor and EEG adapter. It searches multiple text-view laws by held-out alignment and uses a calibrated linear/rotation map. Our Stage C reuses the pinned numerical LeJEPA objective, but changes the modality pair, anchor, encoder training scope, views, sample sizes, architecture, representation health, and evaluation. Our two fixed view arms are not full PVS.
- [ ] Confirm exact reference alignment implementation (center/whiten protocol, rotation/Procrustes, ridge, validation reward, dimensionality) and map direction; reproduce a small synthetic alignment check with known geometry. If feasible, reproduce one official released anchor/JEPA example on its own permitted public data without training large language models. Keep that verification separate from EEG–fMRI performance.
- [ ] For EEG–fMRI adaptation compare matched generic/physiological views with equal data and architecture; use reference-style alignment scoring (fitted on calibration, evaluated on separate subjects) alongside forward fixed-target BOLD prediction. Report ridge and orthogonal/whitened variants separately; fit transformations on calibration only, never on dev/test target statistics. Evaluate both directions and controls, keep candidate set fixed. Use existing Stage E matched-preprocessing check; no further architecture sweep.
- [ ] Stage C objective passed numerical tests but joint effective-rank gate failed; adapter outputs remain diagnostics. Do not call projector-only results a failed reproduction of the paper. Compare with rank/dimension-matched PCA, nonlearned view averaging and unrestricted baselines.
- [ ] A genuine PVS-inspired experiment would select among a prespecified candidate view family using a separate paired validation budget (count this). Do not relabel generic-versus-phase comparison as automatic PVS. Larger unpaired data and additional paired budgets remain conditional on approval.

## B4 — later comparators, not prerequisites for the next pilot

- UBM and independent fMRI foundation encoders are not yet run. Use native model processors, versioned released weights, compatible fMRI format and native pooling/attention probes before drawing comparative claims.
- CCA/reduced-rank regression and paired contrastive learning should be added for a full alignment study. Relevant semi-supervised EEG–fMRI methods should be evaluated only when task and data compatibility allow; signal prediction and connectivity prediction are different tasks.

## Gate and reporting

Produce one fidelity matrix (paper-native / matched-budget / ablation / unavailable), a protocol diff, smoke-test results and blockers. A failure to reproduce a paper's number under different splits, targets or budgets does not invalidate the paper. Do not cite paper scores in a common leaderboard unless the evaluation is actually matched. No test unlocking or new dataset/model scale-up without approval. Commit public-safe source/config/report changes; keep paths, IDs, weights, raw data and individual predictions under ignored local storage.

The original paper's full PDF was not accessible to the reviewing assistant through direct browsing; table-indexed proceedings excerpts and official source were inspected. Verify the original complete PDF locally before asserting exact reproduction. The cluster execution and checkpoint availability remain unverified in this audit.

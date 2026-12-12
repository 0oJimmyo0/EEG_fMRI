# NeuroBOLT baseline replication

**Status: partial.** Both authorized bridge target arms completed; exact paper-split replication remains blocked. The authorized bridge is complete; this is not an exact paper-split replication. The five locked participants and eight scans remain excluded. See [baseline fidelity audit](BASELINE_FIDELITY.md) and [pilot report](ICME_PILOT_REPORT.md) for the preceding work.

## Published configuration

The [paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/29c294ddc628c94cd2c636383ef106c1-Paper-Conference.pdf) reports inter-subject training with 30 epochs, batch size 64, AdamW betas (0.9, 0.99), peak learning rate 0.0003, cosine decay to 0.000001, five warmup epochs, weight decay 0.05, layer decay 0.65 and drop path 0.1. The hyperparameters are confirmed against Table 5 and the released implementation. The released defaults include 20 epochs and batch size 16. The prior audit describes a 0.5 Hz EEG high-pass, epoch centering and µV/100 scaling; BOLD is low-pass filtered at 0.15 Hz and normalized using the run-centered 95th percentile of absolute amplitude. The participant split and software versions differ from the published experiment. Run-specific target normalization uses evaluation-run BOLD statistics and is retrospective.

The [official dataset card](https://huggingface.co/datasets/NeurdyLab/NeuroBOLT) describes 22 participants, 29 scans and DiFuMo-64. The checked dataset revision is `dcec0d2c7fb2e8902b54f5b0245e847667937ea4`; the exact Thalamus label and authorized-scan alignment were checked. The released split includes locked scans, so exact reproduction cannot be executed under current access restrictions. Published results are listed below; complete-scan and participant aggregation are distinguished in the bridge results.

## Source and safety

The existing clean official checkout is `b51b966516a9b0c0a87e6ee6a7b997101a443394`, remote [soupeeli/NeuroBOLT](https://github.com/soupeeli/NeuroBOLT), GPL-3.0. The dataset card states Apache-2.0; the [checkpoint card](https://huggingface.co/ssssssup/NeuroBOLT) states MIT. Generic LaBraM checkpoint SHA-256 recorded locally: `7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c`. [Dependency versions](neurobolt/environment-freeze.txt) and [launch commands](neurobolt/README.md) are recorded; generic checkpoint backbone mapping was verified; task-trained checkpoint provenance remains unverified and those weights were not used. The task-trained weights have not been evaluated in this audit.

The original `main.py` constructs test datasets and uses test correlation in checkpoint handling. The [working-copy patch](neurobolt/upstream.patch) disables these paths and enforces a fail-closed allowlist. The upstream checkout remains pristine. The original training engine is used for the bridge.

## Results by category

1. **Published results:** inter-subject Thalamus r = 0.453 ± 0.106 and MSE = 0.208 (paper Tables 1 and 6). The split and target protocol differ from this bridge.
2. **Faithfully reproduced results:** none.
3. **Paper recipe on the authorized split:** both target arms were run with calibration-only grouped selection. Results and curves appear below.
4. **Matched protocol:** the following are historical four-epoch feasibility results from the [pilot report](ICME_PILOT_REPORT.md), not a full-schedule replication. They use one four-participant calibration draw, the same Thalamus samples and release-direct targets. They are not comparable to published multi-ROI averages.

| Model | Pearson r | Evaluation R² | RMSE |
| --- | ---: | ---: | ---: |
| Official NeuroBOLT architecture, custom training wrapper | 0.280 | 0.055 | 0.970 |
| Four-bin band power + ridge | 0.266 | 0.047 | 0.975 |
| Frozen LaBraM + ridge | 0.254 | 0.065 | 0.965 |

The historical NeuroBOLT run used 7,906,985 trainable parameters, four epochs and batch 16. It passed finite-gradient and backbone-update checks and reduced full-calibration MSE from 0.992 to 0.801; this is not a demonstrated small-subset overfit. The earlier supervised attempts consumed 0.212 aggregate A6000 hours including failures, and the successful four-epoch NeuroBOLT training took approximately 70 seconds excluding loading and evaluation. The completed official-code bridge below records these quantities. These historical runs are separate from the new two-hour budget and do not establish the requested official-code bridge.

## Executable bridge: current run

**Status: partial.** Exact paper-split reproduction remains blocked by the locked scan policy. The paper's [Table 1](https://arxiv.org/html/2410.05341) reports inter-subject Thalamus Pearson r = 0.453 ± 0.106 and [Table 6](https://arxiv.org/html/2410.05341) reports Thalamus MSE 0.208; these are published values on the paper's 18/5/6 scan split and are not matched to this bridge. Table 5 confirms the hyperparameters listed above. Paper results are context, not a target for selecting settings.

The private, model-specific Python environment no longer has the shared LaBraM path in `sys.path`. Its captured [package versions](neurobolt/environment-freeze.txt) differ from the authors' Python 3.9, PyTorch 2.0 and MNE 1.4.2 environment; the active environment uses Python 3.11, PyTorch 2.12.1, NumPy 2.4.2 and MNE 1.12.1. This is a compatibility deviation, not an author-identical environment. PyTorch reports CUDA 13.2; an RTX A6000 ran the original model. Dependencies were copied into project-local directories, with no shared-environment installs. The pristine checkout remains clean. The reviewable working diff is [upstream.patch](neurobolt/upstream.patch); the supplementary guard, evaluation interface and tests are in [pilot/neurobolt](neurobolt/). The patch and safety checks were validated as described below.

All four calibration and six development scans passed release checksums, 26-channel ordering, unique Thalamus label, frame alignment, and original EEG processing comparison: 5,670 frames in total and maximum absolute EEG difference 0.000601 µV. All ten scans have an MNE boundary annotation at onset zero; using its recorded duration as a time interval gives 187 epoch-interval overlaps. An EEGLAB boundary duration describes removed data and should not automatically be interpreted as a continuous retained signal interval. The original code's MNE handling was retained; whether these overlaps affect interpretation remains a limitation. Individual details remain private.

The released cosine scheduler starts warmup at zero despite the `warmup_lr` argument, and applies layer-specific multipliers to the scheduled rate; this run retains that code behavior. The original training entry point has been patched to require an allowlisted, calibration-only data view, reject cached pickles, avoid all test construction and test-dependent checkpoint selection, and evaluate complete scans separately. Model, loss, optimizer, scheduler and training engine are the original implementations. Four grouped folds select epoch by mean participant validation MSE, with the lowest epoch breaking ties; refit retains the full 30-epoch schedule and stops at the selected epoch. The test suite passed 15 synthetic and integration checks, including rejected inputs before scan loading and an actual original-engine complete-scan metric check across uneven batches. A data-hash check was added immediately before permitted scan loading.

A 16-example A6000 diagnostic verified the generic LaBraM checkpoint mapping, forward shape, finite gradients and a backbone update. Its initial 30-epoch diagnostic reduced MSE from 0.17049 to 0.11764 but failed the prespecified halving threshold. Extending this diagnostic to 200 epochs gave MSE 0.001249 and passed; this memorization test is not a paper-recipe training run. The model has 7,906,985 trainable parameters. The first native fold launch failed before training because upstream `dist_eval` defaults to true on a single GPU; the guarded condition was corrected and the run relaunched. All such allocations count toward the two-hour cap. The four native folds were then submitted with 30 epochs, batch size 64, and the paper's AdamW and schedule settings. Both completed arms and matched controls are reported below.

## Completed authorized bridge

The native and release-direct arms use the same historical four calibration participants and five development participants, four calibration scans and six development scans, with 79.38 and 119.07 target minutes respectively. Development data were used only after grouped calibration selection and refit. The normalized native-target arm is retrospective because each evaluation run supplies its own BOLD normalization statistics.

### Native BOLD targets

Selected epoch: 10 of 30, using participant-grouped calibration validation. [Aggregate training and validation curves](neurobolt/native-curves.png).

| Model | Pearson r | Evaluation R² | Calibration-mean R² | RMSE | Prediction variance | Bias | Author scan-macro r | Author scan-macro MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official NeuroBOLT | 0.277 | 0.031 | 0.031 | 0.503 | 0.038 | -0.100 | 0.299 | 0.246 |
| Four-bin band power + ridge | 0.281 | 0.052 | 0.053 | 0.497 | 0.004 | -0.008 | 0.305 | 0.243 |
| Frozen LaBraM + ridge | 0.272 | 0.075 | 0.075 | 0.491 | 0.015 | -0.008 | 0.298 | 0.236 |

Participant-macro target variance: 0.261.

### Release BOLD targets

Selected epoch: 7 of 30, using participant-grouped calibration validation. [Aggregate training and validation curves](neurobolt/release-curves.png).

| Model | Pearson r | Evaluation R² | Calibration-mean R² | RMSE | Prediction variance | Bias | Author scan-macro r | Author scan-macro MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official NeuroBOLT | 0.241 | 0.019 | 0.019 | 0.988 | 0.104 | -0.169 | 0.260 | 0.964 |
| Four-bin band power + ridge | 0.266 | 0.047 | 0.047 | 0.975 | 0.014 | -0.016 | 0.290 | 0.946 |
| Frozen LaBraM + ridge | 0.254 | 0.065 | 0.065 | 0.965 | 0.056 | -0.021 | 0.281 | 0.920 |

Participant-macro target variance: 0.997.

Aggregate A6000 allocation including failed attempts and preflight: 1.122 GPU-hours (4039 seconds). Native folds, refit and scoring used 2,033 seconds; release-direct folds, refit and scoring used 1,849 seconds; preflight and the failed launch used 157 seconds. Exact Slurm accounting is retained privately. All model and per-scan outputs remain under `.work`.

Pearson r, R², RMSE, prediction variance and signed bias are calculated per scan, averaged within participant, then across participants; the author columns average complete scan correlations and MSE values. The two R² denominators use the evaluation scan mean and the pooled calibration mean respectively. Ridge regularization is selected within calibration by participant-macro Pearson r; NeuroBOLT epoch selection uses participant-macro MSE. Results here reproduce the training recipe on an authorized smaller split and do not verify the paper split.
